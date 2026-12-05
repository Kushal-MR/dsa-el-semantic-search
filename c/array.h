/* Grows a contiguous array geometrically with allocation overflow checks. */
#ifndef ARRAY_H
#define ARRAY_H

#include <stdint.h>
#include <stdlib.h>

/* The caller updates its pointer only on success. Capacity is unchanged on failure. */
static inline void *array_grow(void *data, size_t *capacity, size_t needed,
                               size_t item_size)
{
    if (needed <= *capacity) {
        return data;
    }
    size_t limit = SIZE_MAX / item_size;
    if (needed > limit) {
        return NULL;
    }
    size_t next = *capacity ? *capacity : 1;
    while (next < needed) {
        next = next <= limit / 2 ? next * 2 : limit;
    }
    void *grown = realloc(data, next * item_size);
    if (grown) {
        *capacity = next;
    }
    return grown;
}

#endif
