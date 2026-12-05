/* Provides a monotonic, high-resolution clock for query measurements. */
#ifndef TIMER_H
#define TIMER_H

#ifdef _WIN32
#include <windows.h>

static inline double timer_us(void)
{
    LARGE_INTEGER now, frequency;
    if (!QueryPerformanceCounter(&now) || !QueryPerformanceFrequency(&frequency)) {
        return 0.0;
    }
    return (double)now.QuadPart * 1000000.0 / (double)frequency.QuadPart;
}
#else
#include <time.h>

static inline double timer_us(void)
{
    struct timespec now;
    if (clock_gettime(CLOCK_MONOTONIC, &now) != 0) {
        return 0.0;
    }
    return (double)now.tv_sec * 1000000.0 + (double)now.tv_nsec / 1000.0;
}
#endif

#endif
