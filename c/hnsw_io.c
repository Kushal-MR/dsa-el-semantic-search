/* Saves and loads the index as a versioned, little-endian binary file. */
#include "hnsw_internal.h"

#include <errno.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#include <sys/stat.h>
#include <windows.h>
#else
#include <sys/types.h>
#endif

#define INDEX_MAGIC UINT32_C(0x57534e48)
enum {INDEX_VERSION = 1, IO_BUFFER_BYTES = 65536, FILE_LEVEL_LIMIT = 64};
enum {
    FIELD_MAGIC, FIELD_VERSION, FIELD_DIM, FIELD_METRIC, FIELD_M, FIELD_COUNT,
    FIELD_LEVEL, FIELD_ENTRY, FIELD_EF, FIELD_MODE, FIELD_RNG, HEADER_WORDS
};

_Static_assert(CHAR_BIT == 8 && sizeof(float) == 4 && FLT_RADIX == 2 &&
               FLT_MANT_DIG == 24 && FLT_MAX_EXP == 128,
               "The index format requires IEEE binary32 vectors");

typedef struct {
    FILE *file;
    unsigned char bytes[IO_BUFFER_BYTES];
    size_t used;
} IndexWriter;

typedef struct {
    FILE *file;
    unsigned char bytes[IO_BUFFER_BYTES];
    size_t position;
    size_t available;
    uint64_t remaining;
} IndexReader;

static int flush_words(IndexWriter *writer)
{
    size_t used = writer->used;
    writer->used = 0;
    return fwrite(writer->bytes, 1, used, writer->file) == used;
}

static int write_word(IndexWriter *writer, uint32_t word)
{
    if (writer->used == sizeof(writer->bytes) && !flush_words(writer)) {
        return 0;
    }
    for (unsigned i = 0; i < 4; ++i) {
        writer->bytes[writer->used++] = (unsigned char)(word >> (8 * i));
    }
    return 1;
}

static int read_word(IndexReader *reader, uint32_t *word)
{
    if (reader->remaining < 4) {
        return 0;
    }
    if (reader->position == reader->available) {
        reader->available = fread(reader->bytes, 1, sizeof(reader->bytes), reader->file);
        reader->position = 0;
    }
    if (reader->available - reader->position < 4) {
        return 0;
    }
    const unsigned char *bytes = reader->bytes + reader->position;
    *word = (uint32_t)bytes[0] | ((uint32_t)bytes[1] << 8) |
            ((uint32_t)bytes[2] << 16) | ((uint32_t)bytes[3] << 24);
    reader->position += 4;
    reader->remaining -= 4;
    return 1;
}

static int write_index(FILE *file, const HNSW *index)
{
    IndexWriter writer = {.file = file};
    const uint32_t header[HEADER_WORDS] = {
        [FIELD_MAGIC] = INDEX_MAGIC, [FIELD_VERSION] = INDEX_VERSION,
        [FIELD_DIM] = (uint32_t)index->vectors.dim, [FIELD_METRIC] = (uint32_t)index->vectors.metric,
        [FIELD_M] = (uint32_t)index->max_neighbors, [FIELD_COUNT] = (uint32_t)index->vectors.count,
        [FIELD_LEVEL] = (uint32_t)index->max_level, [FIELD_ENTRY] = (uint32_t)index->entry_point,
        [FIELD_EF] = (uint32_t)index->ef_construction, [FIELD_MODE] = (uint32_t)index->neighbour_mode,
        [FIELD_RNG] = index->random_state
    };
    for (size_t i = 0; i < HEADER_WORDS; ++i) {
        if (!write_word(&writer, header[i])) {
            return 0;
        }
    }
    size_t coordinates = index->vectors.count * index->vectors.dim;
    for (size_t i = 0; i < coordinates; ++i) {
        uint32_t bits;
        memcpy(&bits, &index->vectors.data[i], sizeof(bits));
        if (!write_word(&writer, bits)) {
            return 0;
        }
    }
    for (size_t id = 0; id < index->vectors.count; ++id) {
        const Node *node = &index->nodes[id];
        if (!write_word(&writer, (uint32_t)node->level)) {
            return 0;
        }
        for (int layer = 0; layer <= node->level; ++layer) {
            const Neighbors *links = &node->layers[layer];
            if (!write_word(&writer, (uint32_t)links->count)) {
                return 0;
            }
            for (size_t i = 0; i < links->count; ++i) {
                if (!write_word(&writer, (uint32_t)links->ids[i])) {
                    return 0;
                }
            }
        }
    }
    return flush_words(&writer);
}

static FILE *open_exclusive(const char *path)
{
#ifdef _WIN32
    int fd = _open(path, _O_CREAT | _O_EXCL | _O_WRONLY | _O_BINARY, _S_IREAD | _S_IWRITE);
    if (fd < 0) {
        return NULL;
    }
    FILE *file = _fdopen(fd, "wb");
    if (!file) {
        int error = errno;
        _close(fd);
        remove(path);
        errno = error;
    }
    return file;
#else
    return fopen(path, "wbx");
#endif
}

static int replace_file(const char *temporary, const char *path)
{
#ifdef _WIN32
    return MoveFileExA(temporary, path, MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) != 0;
#else
    return rename(temporary, path) == 0;
#endif
}

int hnsw_save(const HNSW *index, const char *path)
{
    if (!index || !path || !*path) {
        return 0;
    }
    const size_t suffix_bytes = 16;
    size_t length = strlen(path);
    if (length > SIZE_MAX - suffix_bytes) {
        return 0;
    }
    char *temporary = malloc(length + suffix_bytes);
    if (!temporary) {
        return 0;
    }
    memcpy(temporary, path, length);
    FILE *file = NULL;
    for (unsigned attempt = 0; attempt < 32; ++attempt) {
        snprintf(temporary + length, suffix_bytes, ".tmp.%u", attempt);
        file = open_exclusive(temporary);
        if (file || errno != EEXIST) {
            break;
        }
    }
    int success = 0;
    if (file) {
        success = write_index(file, index);
        if (fclose(file) != 0) {
            success = 0;
        }
        if (success) {
            success = replace_file(temporary, path);
        }
        if (!success) {
            remove(temporary);
        }
    }
    free(temporary);
    return success;
}

static uint64_t index_file_size(FILE *file)
{
#ifdef _WIN32
    /* The reader just opened this stream at offset zero. Query its size
       without seeking, using the CRT's 64-bit descriptor API. */
    int fd = _fileno(file);
    int64_t size = fd < 0 ? -1 : _filelengthi64(fd);
    return size > 0 ? (uint64_t)size : 0;
#else
    if (fseeko(file, 0, SEEK_END) != 0) {
        return 0;
    }
    off_t size = ftello(file);
    return size > 0 && fseeko(file, 0, SEEK_SET) == 0 ? (uint64_t)size : 0;
#endif
}

static int read_vectors(IndexReader *reader, HNSW *index, size_t count)
{
    size_t coordinates = count * index->vectors.dim;
    for (size_t i = 0; i < coordinates; ++i) {
        uint32_t bits;
        if (!read_word(reader, &bits)) {
            return 0;
        }
        memcpy(&index->vectors.data[i], &bits, sizeof(bits));
        if (!isfinite(index->vectors.data[i])) {
            return 0;
        }
    }
    return 1;
}

static int read_node(IndexReader *reader, HNSW *index, Node *node, size_t node_count)
{
    uint32_t level;
    if (!read_word(reader, &level) || level > (uint32_t)index->max_level) {
        return 0;
    }
    node->level = (int)level;
    node->layers = calloc((size_t)level + 1, sizeof(*node->layers));
    if (!node->layers) {
        return 0;
    }
    for (int layer = 0; layer <= node->level; ++layer) {
        Neighbors *links = &node->layers[layer];
        uint32_t count;
        if (!read_word(reader, &count) || count > hnsw_degree_limit(index, layer) ||
            count > reader->remaining / 4 || !hnsw_reserve_neighbors(links, count)) {
            return 0;
        }
        links->count = count;
        for (size_t i = 0; i < count; ++i) {
            uint32_t id;
            if (!read_word(reader, &id) || id >= node_count) {
                return 0;
            }
            links->ids[i] = (int32_t)id;
        }
    }
    return 1;
}

static HNSW *read_index(IndexReader *reader)
{
    uint32_t header[HEADER_WORDS];
    for (size_t i = 0; i < HEADER_WORDS; ++i) {
        if (!read_word(reader, &header[i])) {
            return NULL;
        }
    }
    uint32_t dim = header[FIELD_DIM], n = header[FIELD_COUNT];
    uint32_t entry = header[FIELD_ENTRY], level = header[FIELD_LEVEL];
    if (header[FIELD_MAGIC] != INDEX_MAGIC || header[FIELD_VERSION] != INDEX_VERSION ||
        dim == 0 || dim > INT_MAX || header[FIELD_METRIC] > METRIC_COSINE ||
        header[FIELD_M] > INT32_MAX / 2 || header[FIELD_EF] > INT_MAX ||
        header[FIELD_MODE] > NEIGHBOUR_SIMPLE || n > INT32_MAX ||
        n > reader->remaining / ((uint64_t)dim * 4 + 8)) {
        return NULL;
    }
    if (n == 0 ? (entry != UINT32_MAX || level != UINT32_MAX)
               : (entry >= n || level > FILE_LEVEL_LIMIT)) {
        return NULL;
    }

    HNSW *index = hnsw_create_with_mode((int)dim, (Metric)header[FIELD_METRIC],
                                       (int)header[FIELD_M], (int)header[FIELD_EF],
                                       header[FIELD_RNG], (NeighbourMode)header[FIELD_MODE]);
    if (!index) {
        return NULL;
    }
    if (n > 0) {
        if (!hnsw_reserve_nodes(index, n) || !vector_store_reserve(&index->vectors, n) ||
            !read_vectors(reader, index, n)) {
            goto invalid;
        }
        /* Zero-initialize all node slots so a partially loaded file can be freed. */
        memset(index->nodes, 0, (size_t)n * sizeof(*index->nodes));
        index->vectors.count = n;
        index->entry_point = (int)entry;
        index->max_level = (int)level;
        for (size_t i = 0; i < n; ++i) {
            if (!read_node(reader, index, &index->nodes[i], n)) {
                goto invalid;
            }
        }
    }
    if (reader->remaining == 0 && !ferror(reader->file) && hnsw_graph_valid(index)) {
        return index;
    }

invalid:
    hnsw_free(index);
    return NULL;
}

HNSW *hnsw_load(const char *path)
{
    if (!path || !*path) {
        return NULL;
    }
    FILE *file = fopen(path, "rb");
    if (!file) {
        return NULL;
    }
    uint64_t size = index_file_size(file);
    IndexReader reader = {.file = file, .remaining = size};
    HNSW *index = size < HEADER_WORDS * 4 || size % 4 != 0 ? NULL : read_index(&reader);
    fclose(file);
    return index;
}
