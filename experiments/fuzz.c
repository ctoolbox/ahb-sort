// Randomized comparison of all four typed sorts against qsort.
//
// Each round picks a size, a width for the value range (8 to 64 bits), one of
// ten shapes and a position for the range, including positions that straddle
// the sign boundary or touch the limits of the type. The fuzz target of the
// Makefile builds this with the sanitizers on.
//
// Usage: fuzz [rounds [largest size]]      default: 2000 rounds, 200000

#include <errno.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include "../ahb_sort.h"
static uint64_t s = 0x243F6A8885A308D3ULL;
static uint64_t rnd(void) {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
}
#define CMP(name, T)                                                                                         \
    static int name(const void *a, const void *b) {                                                          \
        T x = *(const T *)a, y = *(const T *)b;                                                              \
        return (x > y) - (x < y);                                                                            \
    }
CMP(c_i32, int32_t)
CMP(c_u32, uint32_t)
CMP(c_i64, int64_t)
CMP(c_u64, uint64_t)

static size_t fails, runs;
/* shapes: 0 uniform, 1 uniform with cleared low bits, 2 product skew, 3 uniform + one far outlier,
   4 top digit constant (two high bits vary), 5 uniform then 5% sorted prefix, 6 descending runs,
   7 ascending with local noise, 8 one value in three, 9 crowded round the middle */
static void gen(uint64_t *v, size_t n, unsigned bits, int shape) {
    uint64_t mask = bits >= 64 ? ~0ULL : ((1ULL << bits) - 1);
    for (size_t i = 0; i < n; i++) {
        uint64_t x = rnd() & mask;
        if (shape == 1) x &= ~0x7FFULL;
        if (shape == 2) x = ((rnd() & 0xFFFFF) * (rnd() & 0xFFFFF)) & mask;
        if (shape == 4) x = (x & (mask >> 3)) | (mask & ~(mask >> 1));
        v[i] = x;
    }
    if (shape == 3) v[rnd() % n] = mask;
    if (shape == 6)
        for (size_t i = 0; i < n; i++)
            v[i] = (v[i - i % 500] + 500 - i % 500) & mask;
    if (shape == 7)
        for (size_t i = 0; i < n; i++)
            v[i] = ((mask / n) * i + rnd() % (mask / n * 16 + 1)) & mask;
    if (shape == 8)
        for (size_t i = 0; i < n; i++)
            if (rnd() % 3 == 0) v[i] = mask / 3;
    if (shape == 9)
        for (size_t i = 0; i < n; i++)
            v[i] = (mask / 2 + (v[i] >> (rnd() % bits)) / 2) & mask;
    if (shape == 5)
        for (size_t i = 0; i < n / 20; i++)
            v[i] = (mask / n) * i;
}

static size_t positive(const char *arg, size_t limit) {
    char *end;
    errno = 0;
    uintmax_t value = strtoumax(arg, &end, 10);
    if (arg[0] < '0' || arg[0] > '9' || *end || errno || !value || value > limit) {
        fprintf(stderr, "expected a positive integer up to %zu\n", limit);
        exit(2);
    }
    return (size_t)value;
}

static void *allocate(size_t bytes) {
    void *p = malloc(bytes);
    if (!p) {
        fprintf(stderr, "out of memory\n");
        exit(2);
    }
    return p;
}

#define RUN(T, U, sfx, cmp)                                                                                  \
    do {                                                                                                     \
        T *a = allocate(n * sizeof(T)), *b = allocate(n * sizeof(T));                                        \
        for (size_t i = 0; i < n; i++) {                                                                     \
            a[i] = (T)(U)(v[i] + offset);                                                                    \
            b[i] = a[i];                                                                                     \
        }                                                                                                    \
        ahb_sort_##sfx(a, n);                                                                                \
        qsort(b, n, sizeof(T), cmp);                                                                         \
        runs++;                                                                                              \
        if (memcmp(a, b, n * sizeof(T))) {                                                                   \
            fails++;                                                                                         \
            printf("FAIL %s n=%zu bits=%u shape=%d offset=%llu\n", #sfx, n, bits, shape,                     \
                   (unsigned long long)offset);                                                              \
        }                                                                                                    \
        free(a);                                                                                             \
        free(b);                                                                                             \
    } while (0)

int main(int argc, char **argv) {
    if (argc > 3) {
        fprintf(stderr, "usage: fuzz [rounds [largest size]]\n");
        return 2;
    }
    size_t iters = argc > 1 ? positive(argv[1], SIZE_MAX / 4) : 2000;
    size_t cap = argc > 2 ? positive(argv[2], SIZE_MAX / sizeof(uint64_t)) : 200000;
    uint64_t *v = allocate(cap * sizeof(*v));
    for (size_t it = 0; it < iters; it++) {
        size_t limit = it % 10 == 0 || cap < 9016 ? cap : 9016;
        size_t first = limit < 17 ? 1 : 17;
        size_t n = first + rnd() % (limit - first + 1);
        if (it % 7 == 0) {
            static const size_t edge[] = {1023, 1024, 1025, 65535, 65536, 65537, 2047, 2048, 4096};
            n = edge[rnd() % (sizeof(edge) / sizeof(edge[0]))];
            if (n > cap) n = cap;
        }
        unsigned bits = 8 + rnd() % 57;
        int shape = rnd() % 10;
        gen(v, n, bits, shape);
        /* offsets that put the range across the sign boundary and at the type limits */
        uint64_t offs[5] = {0, rnd(), 0x7FFFFFFFULL - (rnd() & 0xFFFF),
                            0x7FFFFFFFFFFFFFFFULL - (rnd() & 0xFFFFFF), ~0ULL - (rnd() & 0xFFF)};
        uint64_t offset = offs[rnd() % 5];
        RUN(int32_t, uint32_t, i32, c_i32);
        RUN(uint32_t, uint32_t, u32, c_u32);
        RUN(int64_t, uint64_t, i64, c_i64);
        RUN(uint64_t, uint64_t, u64, c_u64);
    }
    free(v);
    printf("%zu runs, %zu failures\n", runs, fails);
    return fails != 0;
}
