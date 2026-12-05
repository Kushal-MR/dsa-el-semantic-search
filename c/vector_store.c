/* Manages contiguous vector storage and normalizes cosine vectors on insert. */
#include "vector_store.h"

#include "array.h"
#include <string.h>

void vector_store_init(VectorStore *store, size_t dim, Metric metric)
{
    *store = (VectorStore){.dim = dim, .metric = metric};
}

int vector_store_reserve(VectorStore *store, size_t needed)
{
    if (store->dim == 0 || store->dim > SIZE_MAX / sizeof(float)) {
        return 0;
    }
    if (needed <= store->capacity) {
        return 1;
    }
    float *data = array_grow(store->data, &store->capacity, needed,
                             store->dim * sizeof(float));
    if (!data) {
        return 0;
    }
    store->data = data;
    return 1;
}

int vector_store_append(VectorStore *store, const float *vector)
{
    if (!metric_valid(store->metric) || !vector_is_finite(vector, store->dim) ||
        store->count == SIZE_MAX || !vector_store_reserve(store, store->count + 1)) {
        return 0;
    }
    float *destination = store->data + store->count * store->dim;
    if (store->metric == METRIC_COSINE) {
        if (!vector_normalize(destination, vector, store->dim)) {
            return 0;
        }
    } else {
        memcpy(destination, vector, store->dim * sizeof(float));
    }
    ++store->count;
    return 1;
}

const float *vector_store_at(const VectorStore *store, size_t id)
{
    return store->data + id * store->dim;
}

void vector_store_free(VectorStore *store)
{
    free(store->data);
    *store = (VectorStore){0};
}
