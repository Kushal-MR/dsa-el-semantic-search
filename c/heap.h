/* Declares binary min-heaps and max-heaps for distance and node ID pairs. */
#ifndef HEAP_H
#define HEAP_H
#include <stddef.h>
#include <stdint.h>

typedef struct {
    int32_t id;
    float distance;
} HeapItem;

typedef enum {HEAP_MIN, HEAP_MAX} HeapOrder;

typedef struct {
    HeapItem *items;
    size_t count;
    size_t capacity;
    HeapOrder order;
} Heap;

/* Returns a negative, zero or positive value in nearest-first order. */
int heap_item_compare(HeapItem a, HeapItem b);
int heap_reserve(Heap *heap, size_t needed);
int heap_push(Heap *heap, HeapItem item);
const HeapItem *heap_peek(const Heap *heap);
int heap_pop(Heap *heap, HeapItem *out);
/* Keeps the closest limit items in a max-heap. limit must be positive. */
int heap_keep_nearest(Heap *heap, HeapItem item, size_t limit);
void heap_free(Heap *heap);
#endif
