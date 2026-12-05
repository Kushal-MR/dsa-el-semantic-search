/* Supplies a seedable generator for graph levels and repeatable test data. */
#ifndef SEARCH_RANDOM_H
#define SEARCH_RANDOM_H
#include <stdint.h>

static inline uint32_t random_u32(uint32_t *state)
{
    /* Unsigned overflow is intentional in this linear congruential generator. */
    *state = *state * UINT32_C(1664525) + UINT32_C(1013904223);
    return *state;
}

static inline double random_open_unit(uint32_t *state)
{
    return ((double)random_u32(state) + 0.5) / 4294967296.0;
}
#endif
