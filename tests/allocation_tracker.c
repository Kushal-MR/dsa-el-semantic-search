/* Checks that project allocations balance on Windows, where ASan lacks leak detection. */
#include <stdio.h>
#include <stdlib.h>

static size_t allocations, live;

static void check_allocations(void)
{
    fprintf(stderr, "Project allocation check: %zu allocations, %zu live at exit\n",
            allocations, live);
    if (live != 0) {
        abort();
    }
}

static void *track_new(void *pointer)
{
    if (pointer) {
        if (allocations == 0 && atexit(check_allocations) != 0) {
            abort();
        }
        ++allocations;
        ++live;
    }
    return pointer;
}

void *tracked_malloc(size_t bytes)
{
    return track_new(malloc(bytes));
}

void *tracked_calloc(size_t count, size_t bytes)
{
    return track_new(calloc(count, bytes));
}

void *tracked_realloc(void *pointer, size_t bytes)
{
    if (bytes == 0) {
        abort();
    }
    return pointer ? realloc(pointer, bytes) : track_new(realloc(NULL, bytes));
}

void tracked_free(void *pointer)
{
    if (pointer) {
        if (live == 0) {
            abort();
        }
        --live;
    }
    free(pointer);
}
