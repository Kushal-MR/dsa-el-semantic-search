/* Stores equal-length vectors in a single growable array indexed by ID. */
#ifndef VECTOR_STORE_H
#define VECTOR_STORE_H

#include "distance.h"

typedef struct {
    float *data;
    size_t count;
    size_t capacity;
    size_t dim;
    Metric metric;
} VectorStore;

void vector_store_init(VectorStore *store, size_t dim, Metric metric);
int vector_store_reserve(VectorStore *store, size_t needed);
int vector_store_append(VectorStore *store, const float *vector);
const float *vector_store_at(const VectorStore *store, size_t id);
void vector_store_free(VectorStore *store);

#endif
