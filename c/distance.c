/* Implements squared Euclidean and cosine distance over runtime dimensions. */
#include "distance.h"

#include <math.h>

int metric_valid(Metric metric)
{
    return metric == METRIC_L2 || metric == METRIC_COSINE;
}

int vector_is_finite(const float *vector, size_t dim)
{
    if (!vector) {
        return 0;
    }
    for (size_t i = 0; i < dim; ++i) {
        if (!isfinite(vector[i])) {
            return 0;
        }
    }
    return 1;
}

int vector_normalize(float *out, const float *vector, size_t dim)
{
    if (!out || !vector || dim == 0) {
        return 0;
    }
    double squared_norm = 0.0;
    for (size_t i = 0; i < dim; ++i) {
        squared_norm += (double)vector[i] * vector[i];
    }
    if (!isfinite(squared_norm)) {
        return 0;
    }
    double scale = squared_norm == 0.0 ? 1.0 : 1.0 / sqrt(squared_norm);
    for (size_t i = 0; i < dim; ++i) {
        out[i] = (float)(vector[i] * scale);
    }
    return 1;
}

float distance_l2(const float *a, const float *b, size_t dim)
{
    float sum = 0.0f;
    for (size_t i = 0; i < dim; ++i) {
        float delta = a[i] - b[i];
        sum += delta * delta;
    }
    return sum;
}

static float one_minus_cosine(double similarity)
{
    if (similarity > 1.0) {
        similarity = 1.0;
    } else if (similarity < -1.0) {
        similarity = -1.0;
    }
    return (float)(1.0 - similarity);
}

float distance_cosine(const float *a, const float *b, size_t dim)
{
    double dot = 0.0, norm_a = 0.0, norm_b = 0.0;
    for (size_t i = 0; i < dim; ++i) {
        double x = a[i], y = b[i];
        dot += x * y;
        norm_a += x * x;
        norm_b += y * y;
    }
    if (norm_a == 0.0 || norm_b == 0.0) {
        return 1.0f;
    }
    return one_minus_cosine(dot / sqrt(norm_a * norm_b));
}

float distance_normalized(Metric metric, const float *a, const float *b, size_t dim)
{
    if (metric == METRIC_L2) {
        return distance_l2(a, b, dim);
    }
    double dot = 0.0;
    for (size_t i = 0; i < dim; ++i) {
        dot += (double)a[i] * b[i];
    }
    return one_minus_cosine(dot);
}
