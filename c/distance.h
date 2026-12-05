/* Defines the metrics and vector math shared by both search engines. */
#ifndef DISTANCE_H
#define DISTANCE_H

#include <stddef.h>

typedef enum {
    METRIC_L2 = 0,
    METRIC_COSINE = 1
} Metric;

int metric_valid(Metric metric);
int vector_is_finite(const float *vector, size_t dim);
/* Supports in-place normalization and leaves a zero vector as zero. */
int vector_normalize(float *out, const float *vector, size_t dim);
float distance_l2(const float *a, const float *b, size_t dim);
float distance_cosine(const float *a, const float *b, size_t dim);
/* Inputs have already been normalized. A zero vector has distance 1. */
float distance_normalized(Metric metric, const float *a, const float *b, size_t dim);

#endif
