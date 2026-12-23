// Included in the cached interpreter build's VI handler. No VI timer or
// display is enabled. The guest writes VI_CURRENT after drawing each frame.
#include "device/device.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static uint64_t now_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts)) abort();
    return (uint64_t)ts.tv_sec * 1000000000 + ts.tv_nsec;
}

static void bench_tick(uint32_t t) {
    static uint64_t start;
    static FILE *out;
    static unsigned count, limit;
    uint64_t stop = now_ns();
    if (!out) {
        out = fopen(getenv("LC_OUTPUT"), "wb");
        limit = atoi(getenv("LC_TICKS"));
        if (!out || !limit) abort();
    }
    if (t != ++count) abort();
    uint32_t *ram = g_dev.rdram.dram;
    if (fwrite(ram + 0xf900/4, 1, 256, out) != 256 ||
        fwrite(ram + 0x6000/4, 1, 38400, out) != 38400) abort();
    printf("%llu 0 0\n", (unsigned long long)(start ? stop - start : 0));
    if (count == limit) {
        if (fclose(out) || fflush(stdout)) abort();
        // This process owns one trial. Stop before executing another opcode.
        _Exit(0);
    }
    start = now_ns();
}
