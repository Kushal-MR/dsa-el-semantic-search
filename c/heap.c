/* Implements array-backed priority queues with deterministic tie-breaking. */
#include "heap.h"
#include "array.h"

int heap_item_compare(HeapItem a, HeapItem b)
{
    if (a.distance < b.distance) {
        return -1;
    }
    if (a.distance > b.distance) {
        return 1;
    }
    return (a.id > b.id) - (a.id < b.id);
}

static int comes_first(const Heap *heap, HeapItem a, HeapItem b)
{
    int comparison = heap_item_compare(a, b);
    return heap->order == HEAP_MIN ? comparison < 0 : comparison > 0;
}

int heap_reserve(Heap *heap, size_t needed)
{
    if (needed <= heap->capacity) {
        return 1;
    }
    HeapItem *items = array_grow(heap->items, &heap->capacity, needed, sizeof(*items));
    if (!items) {
        return 0;
    }
    heap->items = items;
    return 1;
}

int heap_push(Heap *heap, HeapItem item)
{
    if (heap->count == SIZE_MAX || !heap_reserve(heap, heap->count + 1)) {
        return 0;
    }
    size_t index = heap->count++;
    while (index > 0) {
        size_t parent = (index - 1) / 2;
        if (!comes_first(heap, item, heap->items[parent])) {
            break;
        }
        heap->items[index] = heap->items[parent];
        index = parent;
    }
    heap->items[index] = item;
    return 1;
}

const HeapItem *heap_peek(const Heap *heap)
{
    return heap->count ? heap->items : NULL;
}

static void sift_down(Heap *heap, HeapItem item)
{
    size_t index = 0;
    while (index < heap->count / 2) {
        size_t child = index * 2 + 1;
        size_t right = child + 1;
        if (right < heap->count && comes_first(heap, heap->items[right], heap->items[child])) {
            child = right;
        }
        if (!comes_first(heap, heap->items[child], item)) {
            break;
        }
        heap->items[index] = heap->items[child];
        index = child;
    }
    heap->items[index] = item;
}

int heap_pop(Heap *heap, HeapItem *out)
{
    if (heap->count == 0) {
        return 0;
    }
    *out = heap->items[0];
    --heap->count;
    if (heap->count) {
        sift_down(heap, heap->items[heap->count]);
    }
    return 1;
}

int heap_keep_nearest(Heap *heap, HeapItem item, size_t limit)
{
    if (heap->count < limit) {
        return heap_push(heap, item);
    }
    if (heap_item_compare(item, heap->items[0]) < 0) {
        sift_down(heap, item);
    }
    return 1;
}

void heap_free(Heap *heap)
{
    free(heap->items);
    *heap = (Heap){.order = heap->order};
}
