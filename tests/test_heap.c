/* Compares both heap orders and the bounded top-k heap against qsort. */
#include "heap.h"
#include "random.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>

static int compare_items(const void *left, const void *right)
{
    const HeapItem *a = left, *b = right;
    if (a->distance != b->distance) {
        return a->distance < b->distance ? -1 : 1;
    }
    return a->id - b->id;
}

static void assert_item(HeapItem actual, HeapItem expected)
{
    assert(actual.id == expected.id && actual.distance == expected.distance);
}

static void test_random_heaps(void)
{
    enum {COUNT = 4096, TOP_K = 23};
    HeapItem sorted[COUNT];
    Heap min = {.order = HEAP_MIN}, max = {.order = HEAP_MAX};
    Heap nearest = {.order = HEAP_MAX};
    uint32_t seed = 42;
    HeapItem item;
    assert(heap_peek(&min) == NULL && !heap_pop(&min, &item));
    for (int i = 0; i < COUNT; ++i) {
        /* Tied distances exercise ordering by ID. */
        item = (HeapItem){i, (float)(random_u32(&seed) % 257)};
        sorted[i] = item;
        assert(heap_push(&min, item));
        assert(heap_push(&max, item));
        assert(heap_keep_nearest(&nearest, item, TOP_K));
    }
    qsort(sorted, COUNT, sizeof(*sorted), compare_items);
    assert_item(*heap_peek(&min), sorted[0]);
    assert_item(*heap_peek(&max), sorted[COUNT - 1]);
    for (int i = 0; i < COUNT; ++i) {
        assert(heap_pop(&min, &item));
        assert_item(item, sorted[i]);
        assert(heap_pop(&max, &item));
        assert_item(item, sorted[COUNT - 1 - i]);
    }
    for (int i = TOP_K - 1; i >= 0; --i) {
        assert(heap_pop(&nearest, &item));
        assert_item(item, sorted[i]);
    }
    assert(!heap_pop(&max, &item) && !heap_pop(&nearest, &item));
    assert(heap_push(&max, (HeapItem){31, 2.0f}));
    assert(heap_pop(&max, &item) && item.id == 31);
    assert(!heap_reserve(&max, SIZE_MAX));
    heap_free(&min);
    heap_free(&max);
    heap_free(&nearest);
}

int main(void)
{
    test_random_heaps();
    puts("min-heap, max-heap, and bounded top-k tests passed (4096 randomized items)");
    return 0;
}
