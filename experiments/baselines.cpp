// Times AHB Sort against stronger baselines than benchmark.c uses:
//
//   std::sort      the C++ standard library's comparison sort
//   pdqsort        pattern-defeating quicksort (Orson Peters)
//   ska_sort       in-place radix sort (Malte Skarupke)
//   ska_sort_copy  the same author's out-of-place radix sort
//   radix-256      the byte-wise LSD radix sort from benchmark.c
//   radix-2048     an LSD radix sort with 11-bit digits: three passes
//
// pdqsort.h and ska_sort.hpp are not part of this repository. `make baselines`
// downloads them into experiments/third_party/.
//
// The inputs are the six shapes of the main benchmark plus eleven sets of other
// shapes. Each set was written to be an independent check and was then used
// to tune or fix the sort, except where its comment says otherwise.
//
// Built with -DAHB_PREVIOUS, the program also times an earlier version of the
// header, linked in as ahb_previous(); see `make compare` in the Makefile.
//
// Usage: baselines [--check] [--set NAME]... [size ...]
//        sets: tuning set1 set2 set3 set4 set5 set6 set7 set8 set9 set10 set11 all      default: tuning and set3
//        default sizes: 100000 1000000 5000000

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <vector>

#include "third_party/pdqsort.h"
#include "third_party/ska_sort.hpp"

#ifdef AHB_REPORT
static size_t depth, max_depth, allocations, live_bytes, peak_bytes, failures_to_allocate, fallbacks;
static size_t reused, known_ranges;

static void report(const char *event, size_t value, size_t detail) {
    if (!strcmp(event, "enter")) {
        if (++depth > max_depth) max_depth = depth;
    } else if (!strcmp(event, "leave")) {
        --depth;
    } else if (!strcmp(event, "allocate")) {
        ++allocations;
        live_bytes += value;
        peak_bytes = std::max(peak_bytes, live_bytes);
    } else if (!strcmp(event, "release")) {
        live_bytes -= value;
    } else {
        reused += !strcmp(event, "reuse");
        known_ranges += !strcmp(event, "known_range");
        failures_to_allocate += !strcmp(event, "allocation_failed");
        fallbacks += !strcmp(event, "fallback");
        if (depth == 1) printf(" %s(%zu,%zu)", event, value, detail);
    }
}
#define AHB_TRACE report
#endif

extern "C" {
#include "../ahb_sort.h"
}

// ---- Sorts -----------------------------------------------------------------

static std::vector<int> scratch;  // for the sorts that take a caller's buffer

#ifdef AHB_PREVIOUS
extern "C" void ahb_current(int *, int);
extern "C" void ahb_previous(int *, int);
#else
static void ahb_current(int *a, int n) { AHB_Sort(a, n); }
#endif
static void run_std(int *a, int n) { std::sort(a, a + n); }
static void run_pdq(int *a, int n) { pdqsort(a, a + n); }
static void run_ska(int *a, int n) { ska_sort(a, a + n); }

static void run_ska_copy(int *a, int n) {
    if (ska_sort_copy(a, a + n, scratch.data())) memcpy(a, scratch.data(), (size_t)n * sizeof(int));
}

// One byte per pass, as in benchmark.c. Passes where every element has the
// same byte are skipped.
static void run_radix_256(int *arr, int n) {
    uint32_t *data = (uint32_t *)arr, *source = data, *target = (uint32_t *)scratch.data();
    static size_t count[4][256];
    memset(count, 0, sizeof(count));
    for (int i = 0; i < n; i++) {
        uint32_t v = data[i] ^ 0x80000000u;
        data[i] = v;
        count[0][v & 255]++;
        count[1][(v >> 8) & 255]++;
        count[2][(v >> 16) & 255]++;
        count[3][v >> 24]++;
    }
    for (int pass = 0; pass < 4; pass++) {
        int shift = pass * 8;
        if (count[pass][(source[0] >> shift) & 255] == (size_t)n) continue;
        size_t offsets[256], total = 0;
        for (int b = 0; b < 256; b++) {
            offsets[b] = total;
            total += count[pass][b];
        }
        for (int i = 0; i < n; i++) target[offsets[(source[i] >> shift) & 255]++] = source[i];
        std::swap(source, target);
    }
    if (source != data) memcpy(data, source, (size_t)n * sizeof(uint32_t));
    for (int i = 0; i < n; i++) data[i] ^= 0x80000000u;
}

// 11 + 11 + 10 bits: three passes instead of four, with larger tables
static void run_radix_2048(int *arr, int n) {
    uint32_t *data = (uint32_t *)arr, *source = data, *target = (uint32_t *)scratch.data();
    static const int shifts[3] = {0, 11, 22};
    static const uint32_t masks[3] = {2047, 2047, 1023};
    static size_t count[3][2048];
    memset(count, 0, sizeof(count));
    for (int i = 0; i < n; i++) {
        uint32_t v = data[i] ^ 0x80000000u;
        data[i] = v;
        count[0][v & 2047]++;
        count[1][(v >> 11) & 2047]++;
        count[2][v >> 22]++;
    }
    for (int pass = 0; pass < 3; pass++) {
        int shift = shifts[pass];
        uint32_t mask = masks[pass];
        if (count[pass][(source[0] >> shift) & mask] == (size_t)n) continue;
        size_t total = 0;
        for (uint32_t b = 0; b <= mask; b++) {
            size_t c = count[pass][b];
            count[pass][b] = total;
            total += c;
        }
        for (int i = 0; i < n; i++) target[count[pass][(source[i] >> shift) & mask]++] = source[i];
        std::swap(source, target);
    }
    if (source != data) memcpy(data, source, (size_t)n * sizeof(uint32_t));
    for (int i = 0; i < n; i++) data[i] ^= 0x80000000u;
}

// The first entry is the one the others are compared against.
static const struct {
    const char *name;
    void (*sort)(int *, int);
} sorts[] = {
    {"AHB", ahb_current},
#ifdef AHB_PREVIOUS
    {"previous", ahb_previous},
#endif
    {"std::sort", run_std},     {"pdqsort", run_pdq},        {"ska_sort", run_ska},
    {"ska_copy", run_ska_copy}, {"radix256", run_radix_256}, {"radix2048", run_radix_2048},
};
#ifdef AHB_PAIRED
static const int SORT_COUNT = 2;  // just the two C wrappers, still checked against std::sort
#else
static const int SORT_COUNT = (int)(sizeof(sorts) / sizeof(sorts[0]));
#endif

// ---- Inputs ----------------------------------------------------------------

static uint64_t rng_state;

static uint32_t next_u32() {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 7;
    rng_state ^= rng_state << 17;
    return (uint32_t)(rng_state >> 16);
}

static double next_unit() { return (next_u32() + 1.0) / 4294967297.0; }

static const double PI = 3.14159265358979323846;

// The six shapes of the main benchmark. The sort's thresholds were tuned on these.
static void in_range_1000(int *a, int n) { for (int i = 0; i < n; i++) a[i] = (int)(next_u32() % 1000); }
static void in_range_1e9(int *a, int n) { for (int i = 0; i < n; i++) a[i] = (int)(next_u32() % 1000000000); }
static void in_nearly_sorted(int *a, int n) { for (int i = 0; i < n; i++) a[i] = i + (int)(next_u32() % 10); }
static void in_100_distinct(int *a, int n) {
    int values[100];
    for (int i = 0; i < 100; i++) values[i] = (int)next_u32();
    for (int i = 0; i < n; i++) a[i] = values[next_u32() % 100];
}
static void in_exponential(int *a, int n) { for (int i = 0; i < n; i++) a[i] = (int)(-log(next_unit()) * 1e6); }
static void in_cluster(int *a, int n) {
    for (int i = 0; i < n; i++) a[i] = next_u32() % 100 == 0 ? (int)(next_u32() % 1000000000) : (int)(next_u32() % 1000);
}

// Set 3: twelve shapes. Used to tune the conditions that choose the radix route.
static void in_v_shape(int *a, int n) { for (int i = 0; i < n; i++) a[i] = (i < n / 2 ? n / 2 - i : i - n / 2) * 300; }
static void in_four_waves(int *a, int n) { for (int i = 0; i < n; i++) a[i] = (int)(1e9 + 9e8 * sin(i * (8.0 * PI / n))); }
static void in_forty_waves(int *a, int n) { for (int i = 0; i < n; i++) a[i] = (int)(1e9 + 9e8 * sin(i * (80.0 * PI / n))); }
static void in_sorted_quarter_random(int *a, int n) {
    for (int i = 0; i < n; i++) a[i] = next_u32() % 4 == 0 ? (int)(next_u32() % ((uint32_t)n * 100)) : i * 100;
}
static void in_descending_5pct(int *a, int n) {
    for (int i = 0; i < n; i++) a[i] = next_u32() % 20 == 0 ? (int)(next_u32() % ((uint32_t)n * 100)) : (n - i) * 100;
}
static void in_locally_shuffled(int *a, int n) { for (int i = 0; i < n; i++) a[i] = i * 100 + (int)(next_u32() % 6400); }
static void in_two_rising(int *a, int n) { for (int i = 0; i < n; i++) a[i] = (i & 1) ? 1000000000 + i * 50 : i * 50; }
static void in_uniform_31bit(int *a, int n) { for (int i = 0; i < n; i++) a[i] = (int)(next_u32() >> 1); }
static void in_triangular(int *a, int n) { for (int i = 0; i < n; i++) a[i] = (int)((next_unit() + next_unit()) * 1e9); }
static void in_three_runs(int *a, int n) {
    int third = n / 3 + 1;
    for (int i = 0; i < n; i++) a[i] = (i % third) * 300 + i / third;
}
static void in_sorted_prefix(int *a, int n) {
    for (int i = 0; i < n; i++) a[i] = i < n / 10 ? i * 1000 : (int)(next_u32() % 2000000000);
}
static void in_third_one_value(int *a, int n) {
    for (int i = 0; i < n; i++) a[i] = next_u32() % 3 == 0 ? 123456789 : (int)(next_u32() >> 1);
}

// Set 1: sixteen shapes. Used to fix the bucket limits.
static void h_two_clusters(int *a, int n) { for (int i = 0; i < n; i++) a[i] = (next_u32() & 1) ? (int)(next_u32() % 50000) : 900000000 + (int)(next_u32() % 50000); }
static void h_ten_clusters(int *a, int n) { for (int i = 0; i < n; i++) a[i] = (int)(next_u32() % 10) * 100000000 + (int)(next_u32() % 1000000); }
static void h_half_sorted(int *a, int n) { for (int i = 0; i < n; i++) a[i] = i < n / 2 ? i * 100 : (int)(next_u32() % 1000000000); }
static void h_sorted_tail(int *a, int n) { for (int i = 0; i < n; i++) a[i] = i < n - n / 20 ? i * 100 : (int)(next_u32() % 1000000000); }
static void h_reversed(int *a, int n) { for (int i = 0; i < n; i++) a[i] = (n - i) * 100; }
static void h_sawtooth(int *a, int n) { for (int i = 0; i < n; i++) a[i] = (i % 1000) * 1000000 + (int)(next_u32() % 1000); }
static void h_runs(int *a, int n) { int base = 0; for (int i = 0; i < n; i++) { if (i % 4096 == 0) base = (int)(next_u32() % 1000000000); a[i] = base + (i % 4096) * 16; } }
static void h_gaussian(int *a, int n) { for (int i = 0; i < n; i++) { double x = 0; for (int k = 0; k < 12; k++) x += next_unit(); a[i] = (int)(x / 12.0 * 2e9); } }
static void h_quadratic(int *a, int n) { for (int i = 0; i < n; i++) { double u = next_unit(); a[i] = (int)(u * u * u * u * 2e9); } }
static void h_zipf(int *a, int n) { for (int i = 0; i < n; i++) { double u = next_unit(); a[i] = (int)(1.0 / (u + 1e-9)) ; } }
static void h_300_distinct(int *a, int n) { static int v[300]; for (int i = 0; i < 300; i++) v[i] = (int)(next_u32() >> 1); for (int i = 0; i < n; i++) a[i] = v[next_u32() % 300]; }
static void h_late_distinct(int *a, int n) { static int v[200]; for (int i = 0; i < 200; i++) v[i] = (int)(next_u32() >> 1); for (int i = 0; i < n; i++) a[i] = i < n - n / 50 ? v[next_u32() % 200] : (int)(next_u32() >> 1); }
static void h_low_bits_zero(int *a, int n) { for (int i = 0; i < n; i++) a[i] = (int)((next_u32() >> 1) & ~0xFFFFu); }
static void h_range_10n(int *a, int n) { for (int i = 0; i < n; i++) a[i] = (int)(next_u32() % ((uint32_t)n * 10)); }
static void h_timestamps(int *a, int n) { int t = 1700000000 - n * 3; for (int i = 0; i < n; i++) { t += (int)(next_u32() % 5); a[i] = t + (int)(next_u32() % 2000) - 1000; } }
static void h_mostly_one(int *a, int n) { for (int i = 0; i < n; i++) a[i] = next_u32() % 10 ? 42 : (int)(next_u32() >> 1); }

// Set 2: sixteen shapes. Used to fix the recognition of ordered input.
static void f_three_clusters(int *a, int n) { for (int i = 0; i < n; i++) { uint32_t r = next_u32() % 100; int base = r < 80 ? 0 : r < 95 ? 300000000 : 1900000000; a[i] = base + (int)(next_u32() % 1000000); } }
static void f_log_uniform(int *a, int n) { for (int i = 0; i < n; i++) a[i] = (int)pow(2.0, next_unit() * 30.0); }
static double gauss12() { double x = 0; for (int k = 0; k < 12; k++) x += next_unit(); return x - 6.0; }
static void f_bimodal(int *a, int n) { for (int i = 0; i < n; i++) a[i] = (int)(((next_u32() & 1) ? 5e8 : 1.5e9) + gauss12() * 5e7); }
static void f_interleaved(int *a, int n) { for (int i = 0; i < n; i++) a[i] = (i & 1) ? 1000000000 - i * 50 : i * 50; }
static void f_organ_pipe(int *a, int n) { for (int i = 0; i < n; i++) a[i] = (i < n / 2 ? i : n - i) * 200; }
static void f_blocks_reversed(int *a, int n) { for (int i = 0; i < n; i++) { int block = i / 65536; a[i] = (n / 65536 - block) * 6553600 + (i % 65536) * 100; } }
static void f_5000_distinct(int *a, int n) { static int v[5000]; for (int i = 0; i < 5000; i++) v[i] = (int)(next_u32() >> 1); for (int i = 0; i < n; i++) a[i] = v[next_u32() % 5000]; }
static void f_257_distinct(int *a, int n) { static int v[257]; for (int i = 0; i < 257; i++) v[i] = (int)(next_u32() >> 1); for (int i = 0; i < n; i++) a[i] = v[next_u32() % 257]; }
static void f_extremes(int *a, int n) { for (int i = 0; i < n; i++) { uint32_t r = next_u32() % 2000; a[i] = r == 0 ? INT_MIN : r == 1 ? INT_MAX : (int)(next_u32() % 100000000); } }
static void f_stride_1000(int *a, int n) { for (int i = 0; i < n; i++) a[i] = (int)(next_u32() % 2000000) * 1000; }
static void f_range_100n(int *a, int n) { for (int i = 0; i < n; i++) a[i] = (int)(next_u32() % ((uint32_t)n * 100)); }
static void f_every_tenth(int *a, int n) { for (int i = 0; i < n; i++) a[i] = i % 10 == 0 ? (int)(next_u32() % ((uint32_t)n * 100)) : i * 100; }
static void f_random_walk(int *a, int n) { int x = 1000000000; for (int i = 0; i < n; i++) { x += (int)(next_u32() % 2001) - 1000; a[i] = x; } }
static void f_pareto(int *a, int n) { for (int i = 0; i < n; i++) { double v = 1000.0 / sqrt(next_unit()); a[i] = v > 2e9 ? 2000000000 : (int)v; } }
static void f_top_heavy(int *a, int n) { for (int i = 0; i < n; i++) { double u = next_unit(); a[i] = (int)((1.0 - u * u * u) * 2e9); } }
static void f_scattered_junk(int *a, int n) { static int v[200]; for (int i = 0; i < 200; i++) v[i] = (int)(next_u32() >> 1); for (int i = 0; i < n; i++) a[i] = next_u32() % 50 ? v[next_u32() % 200] : (int)(next_u32() >> 1); }

// Set 4: twelve shapes, timed after the radix route was finished. Nothing was
// tuned on them when they were added; changes made since then have been.
static void g_uniform_24(int *a, int n) { for (int i = 0; i < n; i++) a[i] = (int)(next_u32() & 0xFFFFFF); }
static void g_squared(int *a, int n) { for (int i = 0; i < n; i++) { double u = next_unit(); a[i] = (int)(u * u * 2e9); } }
static void g_bell3(int *a, int n) { for (int i = 0; i < n; i++) a[i] = (int)((next_unit() + next_unit() + next_unit()) / 3.0 * 2e9); }
static void g_rotated(int *a, int n) { for (int i = 0; i < n; i++) a[i] = ((i + n / 3) % n) * 300; }
static void g_block_shuffled(int *a, int n) { for (int i = 0; i < n; i++) a[i] = (i / 256) * 256 * 100 + (int)(next_u32() % 25600); }
static void g_four_rising(int *a, int n) { for (int i = 0; i < n; i++) a[i] = (i % 4) * 500000000 + i * 20; }
static void g_descending_runs(int *a, int n) { int base = 0; for (int i = 0; i < n; i++) { if (i % 1000 == 0) base = (int)(next_u32() % 2000000000); a[i] = base - (i % 1000) * 10; } }
static void g_half_duplicates(int *a, int n) { static int v[1000]; for (int i = 0; i < 1000; i++) v[i] = (int)(next_u32() >> 1); for (int i = 0; i < n; i++) a[i] = (next_u32() & 1) ? v[next_u32() % 1000] : (int)(next_u32() >> 1); }
static void g_signed_wide(int *a, int n) { for (int i = 0; i < n; i++) a[i] = (int)((int64_t)(next_u32() % 4000000001u) - 2000000000); }
static void g_noisy_staircase(int *a, int n) { for (int i = 0; i < n; i++) a[i] = (i / 100) * 1000 + (int)(next_u32() % 50000); }
static void g_bit_reversed(int *a, int n) { for (int i = 0; i < n; i++) { uint32_t x = (uint32_t)i, r = 0; for (int k = 0; k < 23; k++) { r = (r << 1) | (x & 1); x >>= 1; } a[i] = (int)r * 200; } }
static void g_cauchy(int *a, int n) { for (int i = 0; i < n; i++) { double v = tan(PI * (next_unit() - 0.5)) * 1e6; a[i] = v > 2e9 ? 2000000000 : v < -2e9 ? -2000000000 : (int)v; } }

// Set 5: twelve shapes, timed once after the route selection was reworked
// around the measured bucket sizes. Nothing was tuned on them.
static void s_plateaus(int *a, int n) { int v = 0; for (int i = 0; i < n; i++) { if (i % 500 == 0) v = (int)(next_u32() % 2000000) * 1000; a[i] = v; } }
static void s_pairs_swapped(int *a, int n) { for (int i = 0; i < n; i++) a[i] = (i ^ 1) * 100; }
static void s_triangle_waves(int *a, int n) { for (int i = 0; i < n; i++) { int p = i % 5000; a[i] = (p < 2500 ? p : 5000 - p) * 800000; } }
static void s_two_bands(int *a, int n) { for (int i = 0; i < n; i++) a[i] = (next_u32() & 1) ? (int)(next_u32() % 1000000) : 1999000000 + (int)(next_u32() % 1000000); }
static void s_arcsine(int *a, int n) { for (int i = 0; i < n; i++) { double s = sin(PI * next_unit() / 2.0); a[i] = (int)(s * s * 2e9); } }
static void s_up_then_down(int *a, int n) { for (int i = 0; i < n; i++) a[i] = i < n / 2 ? i * 100 : 2000000000 - (i - n / 2) * 100; }
static void s_seven_rising(int *a, int n) { for (int i = 0; i < n; i++) a[i] = (i % 7) * 250000000 + i * 40; }
static void s_every_20th_sorted(int *a, int n) { for (int i = 0; i < n; i++) a[i] = i % 20 == 0 ? i * 400 : (int)(next_u32() >> 1); }
static void s_geometric(int *a, int n) { for (int i = 0; i < n; i++) a[i] = (int)(-log(next_unit()) * 1000.0); }
static void s_half_few_half_random(int *a, int n) { static int v[128]; for (int i = 0; i < 128; i++) v[i] = (int)(next_u32() >> 1); for (int i = 0; i < n; i++) a[i] = i < n / 2 ? v[next_u32() % 128] : (int)(next_u32() >> 1); }
static void s_hashed_counter(int *a, int n) { for (int i = 0; i < n; i++) a[i] = (int)(((uint32_t)i * 2654435761u) >> 1); }
static void s_strided_permutation(int *a, int n) { for (int i = 0; i < n; i++) a[i] = (int)(((uint64_t)i * 7919u) % (uint64_t)n) * 400; }

// Set 6: twelve shapes written before the dense-bulk split was implemented
// and timed once after it was finished.
static void x_descending_plateaus(int *a, int n) { for (int i = 0; i < n; i++) a[i] = ((n - i) / 100) * 1000; }
static void x_sorted_and_random(int *a, int n) { for (int i = 0; i < n; i++) a[i] = (i & 1) ? (int)(next_u32() >> 1) : i * 200; }
static void x_powers_of_two(int *a, int n) { for (int i = 0; i < n; i++) a[i] = (1 << (next_u32() % 30)) + (int)(next_u32() % 4); }
static void x_sorted_with_zeros(int *a, int n) { for (int i = 0; i < n; i++) a[i] = next_u32() % 100 == 0 ? 0 : i * 300 + 1; }
static void x_riffle(int *a, int n) { for (int i = 0; i < n; i++) a[i] = ((i & 1) ? n / 2 + i / 2 : i / 2) * 100 + (int)(next_u32() % 300); }
static void x_band_in_middle(int *a, int n) { for (int i = 0; i < n; i++) a[i] = next_u32() % 20 == 0 ? (int)(next_u32() >> 1) : 1000000000 + (int)(next_u32() % 10000); }
static void x_weak_band(int *a, int n) { for (int i = 0; i < n; i++) a[i] = next_u32() % 5 < 2 ? (int)(next_u32() >> 1) : 500000000 + (int)(next_u32() % 2000); }
static void x_squares_mod_prime(int *a, int n) { for (int i = 0; i < n; i++) a[i] = (int)(((uint64_t)i * (uint64_t)i) % 1000003u) * 1000; }
static void x_blocks_of_16_reversed(int *a, int n) { for (int i = 0; i < n; i++) a[i] = ((i & ~15) + 15 - (i & 15)) * 50; }
static void x_drifting_walk(int *a, int n) { int x = 0; for (int i = 0; i < n; i++) { x += (int)(next_u32() % 2001) - 1000; a[i] = 100000000 + i * 300 + x; } }
static void x_ninety_nine_one_value(int *a, int n) { for (int i = 0; i < n; i++) a[i] = next_u32() % 100 ? 777777777 : (int)(next_u32() >> 1); }
static void x_coarse_grid(int *a, int n) { for (int i = 0; i < n; i++) a[i] = (int)((next_u32() & 0xFFFF) << 12) + (int)(next_u32() & 15); }

// Set 7: held out until the classification, aligned-key and wide-key
// experiments are finished. Use unsigned arithmetic for modular sequences.
static void y_epoch_ticks(int *a, int n) {
    for (int i = 0; i < n; i++) a[i] = (int)((next_u32() % 86400) * 10000u + 123);
}
static void y_jitter(int *a, int n) {
    for (int i = 0; i < n; i++) a[i] = (int)((uint32_t)i * 32 + next_u32() % 97);
    for (int i = 0; i < n / 50; i++) std::swap(a[next_u32() % n], a[next_u32() % n]);
}
static void y_warehouse(int *a, int n) {
    for (int i = 0; i < n; i++) a[i] = (int)((next_u32() % 4096) * 524288u + next_u32() % 32);
}
static void y_tagged_pages(int *a, int n) {
    for (int i = 0; i < n; i++) a[i] = (int)((next_u32() & 0xFFFF8000u) | 0x531u);
}
static void y_sparse_flags(int *a, int n) {
    for (int i = 0; i < n; i++) a[i] = (int)(next_u32() & 0x81111111u);
}
static void y_alternating_blocks(int *a, int n) {
    for (int i = 0; i < n; i++) a[i] = (i / 127) % 2 ? (int)next_u32() : (int)(next_u32() % 11);
}
static void y_five_streams(int *a, int n) {
    for (int i = 0; i < n; i++) a[i] = (int)((i % 5) * 350000000u + (uint32_t)i * 17);
}
static void y_mirrored(int *a, int n) {
    for (int i = 0; i < n; i += 2) {
        a[i] = (int)(next_u32() >> 1);
        if (i + 1 < n) a[i + 1] = -a[i];
    }
}
static void y_sentinels(int *a, int n) {
    for (int i = 0; i < n; i++) {
        unsigned r = next_u32() % 10;
        a[i] = r < 2 ? INT_MIN : r < 4 ? INT_MAX : (int)next_u32();
    }
}
static void y_ring(int *a, int n) {
    for (int i = 0; i < n; i++) a[i] = (int)((uint32_t)i * 1000003u);
}
static void y_batches(int *a, int n) {
    for (int i = 0; i < n; i++) a[i] = (int)next_u32();
    for (int i = 0; i < n; ) {
        int length = std::min(n - i, 1 + (int)(next_u32() % 8192));
        std::sort(a + i, a + i + length);
        if (next_u32() & 1) std::reverse(a + i, a + i + length);
        i += length;
    }
}
static void y_funnels(int *a, int n) {
    for (int i = 0; i < n; i++) {
        uint32_t mask = (1u << (1 + (unsigned)((uint64_t)i * 30 / n))) - 1;
        a[i] = (int)(next_u32() & mask);
    }
}

// Set 8. Keep independent of dispatch tuning through the wide-key work.
static void z_deadlines(int *a, int n) {
    for (int i = 0; i < n; ++i) a[i] = (int)((uint32_t)i * 300u + next_u32() % 60001);
}
static void z_shards(int *a, int n) {
    uint32_t seq[13] = {};
    for (int i = 0; i < n; ++i) {
        unsigned shard = next_u32() % 13;
        a[i] = (int)((shard << 28) | (++seq[shard] & 0x0fffffffu));
    }
}
static void z_missing(int *a, int n) {
    for (int i = 0; i < n; ++i)
        a[i] = next_u32() % 7 ? (int)(next_u32() % 40001) - 20000 : INT_MIN;
}
static void z_runs(int *a, int n) {
    for (int i = 0; i < n; ) {
        int value = (int)next_u32();
        int len = std::min(n - i, 1 + (int)(next_u32() % 53));
        std::fill_n(a + i, len, value);
        i += len;
    }
}
static void z_stripes(int *a, int n) {
    for (int i = 0; i < n; ++i) a[i] = (int)((next_u32() & 0xffff0000u) | (i % 3));
}
static void z_gaps(int *a, int n) {
    for (int i = 0; i < n; ++i) a[i] = (int)((next_u32() % 700001) * 6001u);
}
static void z_delta(int *a, int n) {
    uint32_t value = 0;
    for (int i = 0; i < n; ++i) {
        if (next_u32() % 503 == 0) value = next_u32();
        value += next_u32() % 101 - 50;
        a[i] = (int)value;
    }
}
static void z_window(int *a, int n) {
    for (int i = 0; i < n; ++i) {
        uint32_t block = (uint32_t)(i / 317);
        a[i] = (int)((block * 2654435761u & 0xfff00000u) | (next_u32() & 0xfffffu));
    }
}
static void z_powers(int *a, int n) {
    for (int i = 0; i < n; ++i) {
        uint32_t base = 1u << (next_u32() % 32);
        a[i] = (int)(base + (next_u32() % 9) - 4u);
    }
}
static void z_squares(int *a, int n) {
    for (int i = 0; i < n; ++i) {
        uint32_t x = next_u32() >> 16;
        a[i] = (int)(x * x);
    }
}
static void z_inversions(int *a, int n) {
    for (int i = 0; i < n; ++i) a[i] = (int)(next_u32() >> 2);
    std::sort(a, a + n);
    for (int i = 0; i < n; ) {
        int len = std::min(n - i, 1 + (int)(next_u32() % 197));
        std::reverse(a + i, a + i + len);
        i += len;
    }
}
static void z_recent(int *a, int n) {
    for (int i = 0; i < n; ++i) {
        int history = std::min(i, 16384);
        a[i] = history && next_u32() % 4 ? a[i - 1 - (int)(next_u32() % history)] : (int)next_u32();
    }
}

// Set 9, reserved before the recursive workspace experiments.
static void q_bands(int *a, int n) {
    for (int i = 0; i < n; ++i) {
        uint32_t band = next_u32() % 7;
        a[i] = (int)(band * 700000001u + next_u32() % (1000u << band));
    }
}
static void q_delays(int *a, int n) {
    for (int i = 0; i < n; ++i) {
        uint32_t mask = (1u << (next_u32() % 24)) - 1;
        a[i] = (int)((uint32_t)i * 33 - (next_u32() & mask));
    }
}
static void q_tickets(int *a, int n) {
    for (int i = 0; i < n; ++i)
        a[i] = (int)((uint32_t)(i / 51) * 65537u + next_u32() % 10000);
}
static void q_dual(int *a, int n) {
    for (int i = 0; i < n; ++i) {
        uint32_t x = next_u32();
        a[i] = x % 5 ? (int)(x % 8191) : (int)(0xffffffffu - x % 65521);
    }
}
static void q_tiers(int *a, int n) {
    for (int i = 0; i < n; ++i) {
        uint32_t x = next_u32();
        a[i] = (int)((x & 0xfc000000u) | ((x & 31u) << 12) | ((x >> 5) & 127));
    }
}
static void q_spikes(int *a, int n) {
    for (int i = 0; i < n; ++i)
        a[i] = i % 251 ? (int)((uint32_t)(n - i) * 71) : (int)next_u32();
}
static void q_partitioned(int *a, int n) {
    for (int i = 0; i < n; ++i) {
        uint32_t shard = (uint32_t)((uint64_t)i * 29 / n);
        a[i] = (int)((shard << 27) | (next_u32() >> 5));
    }
}
static void q_stairs(int *a, int n) {
    for (int i = 0; i < n; ++i)
        a[i] = (int)((uint32_t)(i % 997) * 4000001u + (uint32_t)(i / 997));
}
static void q_moving(int *a, int n) {
    for (int i = 0; i < n; ++i) {
        uint32_t x = next_u32() % 100;
        a[i] = x < 42 ? (int)(next_u32() % 4096) : (int)((uint32_t)i * 377 + next_u32() % 31);
    }
}
static void q_floors(int *a, int n) {
    for (int i = 0; i < n; ++i) {
        uint32_t x = next_u32();
        a[i] = (int)(x & ((i & 1) ? 0xaaaaaaaau : 0x55555555u));
    }
}
static void q_bursts(int *a, int n) {
    for (int i = 0; i < n; ) {
        int length = std::min(n - i, 33 + (int)(next_u32() % 1001));
        uint32_t base = next_u32();
        for (int j = 0; j < length; ++j) a[i++] = (int)(base + (uint32_t)j * j);
    }
}
static void q_flips(int *a, int n) {
    for (int i = 0; i < n; ++i) {
        uint32_t x = (uint32_t)i * 151u;
        a[i] = (int)(x ^ (1u << (next_u32() % 32)));
    }
}

// Set 10. Reserved before the sparse counting experiments.
static void r_catalog(int *a, int n) {
    for (int i = 0; i < n; ++i) {
        uint32_t limit = i < n - n / 7 ? 113 : 701;
        a[i] = (int)((next_u32() % limit) * 2654435761u);
    }
}
static void r_returns(int *a, int n) {
    for (int i = 0; i < n; ++i)
        a[i] = i % 103 ? (int)((next_u32() % 59) * 70000001u) : (int)next_u32();
}
static void r_windows(int *a, int n) {
    for (int i = 0; i < n; ++i) {
        int base = (int)((uint64_t)i * 23 / n);
        a[i] = (int)((base * 17 + next_u32() % 31) * 10000019u);
    }
}
static void r_colors(int *a, int n) {
    for (int i = 0; i < n; ++i) a[i] = (int)((next_u32() % 343) * 0x010101u);
}
static void r_extreme(int *a, int n) {
    for (int i = 0; i < n; ++i) {
        int d = (int)(next_u32() % 733);
        a[i] = next_u32() & 1 ? INT_MAX - d : INT_MIN + d;
    }
}
static void r_fade(int *a, int n) {
    for (int i = 0; i < n; ++i)
        a[i] = (next_u32() % (uint32_t)n < (uint32_t)i) ? 42 : (int)next_u32();
}
static void r_holes(int *a, int n) {
    for (int i = 0; i < n; ++i) {
        uint32_t v = next_u32() % 10000000;
        a[i] = (int)((v / 1000) * 100003u + v % 1000);
    }
}
static void r_pingpong(int *a, int n) {
    for (int i = 0; i < n; ++i) {
        uint32_t tick = (uint32_t)i * 29u + next_u32() % 1000;
        a[i] = (int)(i % 3 ? tick : ~tick);
    }
}
static void r_duplicates(int *a, int n) {
    for (int i = 0; i < n; ++i) {
        uint32_t v = (uint32_t)(i / 9) * 199u;
        a[i] = (int)(v ^ (next_u32() % 64));
    }
}
static void r_spans(int *a, int n) {
    for (int i = 0; i < n; ++i) {
        unsigned bits = (unsigned)((uint64_t)i * 24 / n);
        a[i] = (int)(next_u32() >> bits);
    }
}
static void r_routes(int *a, int n) {
    for (int i = 0; i < n; ++i) {
        uint32_t route = (next_u32() % 37) << 26;
        a[i] = (int)(route | ((uint32_t)i & 0x03ffffffu));
    }
}
static void r_pagecold(int *a, int n) {
    for (int i = 0; i < n; ++i) {
        uint32_t v = next_u32();
        a[i] = (int)((v & 0xfffc0000u) | (v % 19 == 0 ? 12345u : 37u));
    }
}

// Set 11. Reserved before experimenting with consecutive duplicates.
static void t_holds(int *a, int n) {
    for (int i = 0; i < n;) {
        int value = (int)next_u32();
        int len = 17 + (int)(next_u32() % 601);
        while (len-- && i < n) a[i++] = value;
    }
}
static void t_thermostat(int *a, int n) {
    int value = 0;
    for (int i = 0; i < n; i++) {
        if (next_u32() % 41 == 0) value = (int)(next_u32() % 81) - 40;
        a[i] = value;
    }
}
static void t_transitions(int *a, int n) {
    for (int i = 0; i < n; i++)
        a[i] = i % 127 == 0 || i > n - n / 9 ? (int)next_u32() : a[i - 1];
}
static void t_beacons(int *a, int n) {
    for (int i = 0; i < n; i++)
        a[i] = (int)((i % 43 ? next_u32() % 7 : next_u32()) * 65537u);
}
static void t_disks(int *a, int n) {
    for (int i = 0; i < n; i++)
        a[i] = (int)((uint32_t)(i / 71) * 2654435761u + (uint32_t)(i % 71));
}
static void t_reverse(int *a, int n) {
    for (int i = 0; i < n; i++) a[i] = (n - i) / 53;
}
static void t_caps(int *a, int n) {
    for (int i = 0; i < n; i++)
        a[i] = i < n / 3 ? i / 3 : INT_MAX - i / 5;
}
static void t_bimodal(int *a, int n) {
    for (int i = 0; i < n; i++)
        a[i] = (int)(next_u32() % 12001) + (i % 5 ? -700000000 : 700000000);
}
static void t_hot(int *a, int n) {
    for (int i = 0; i < n; i++) a[i] = next_u32() % 9 ? -1 : (int)(next_u32() % 2001);
}
static void t_cloned(int *a, int n) {
    for (int i = 0; i < n; i++) a[i] = i % 11 ? a[i - 1] : (int)next_u32();
}
static void t_stacks(int *a, int n) {
    for (int i = 0; i < n; i++)
        a[i] = (int)((uint32_t)(i % 23) * 90000001u + (uint32_t)(i / 512));
}
static void t_rotated(int *a, int n) {
    for (int i = 0; i < n; i++) {
        uint32_t v = next_u32();
        a[i] = (int)((v >> 11) | ((v & 15u) << 28));
    }
}

// `seed` keeps each input's data the same whichever sets are selected.
static const struct {
    const char *set;
    const char *name;
    int seed;
    void (*generate)(int *, int);
} inputs[] = {
    {"tuning", "uniform, range 1000", 0, in_range_1000},
    {"tuning", "uniform, range 1e9", 1, in_range_1e9},
    {"tuning", "nearly sorted", 2, in_nearly_sorted},
    {"tuning", "100 distinct, wide", 3, in_100_distinct},
    {"tuning", "exponential", 4, in_exponential},
    {"tuning", "cluster + 1% outliers", 5, in_cluster},
    {"set3", "V shape", 6, in_v_shape},
    {"set3", "four sine waves", 7, in_four_waves},
    {"set3", "forty sine waves", 8, in_forty_waves},
    {"set3", "sorted, 25% random", 9, in_sorted_quarter_random},
    {"set3", "descending, 5% random", 10, in_descending_5pct},
    {"set3", "locally shuffled", 11, in_locally_shuffled},
    {"set3", "two rising, interleaved", 12, in_two_rising},
    {"set3", "uniform, 31 bits", 13, in_uniform_31bit},
    {"set3", "triangular", 14, in_triangular},
    {"set3", "three sorted runs", 15, in_three_runs},
    {"set3", "10% sorted prefix", 16, in_sorted_prefix},
    {"set3", "one third one value", 17, in_third_one_value},
    {"set1", "two clusters", 0, h_two_clusters},
    {"set1", "ten clusters", 1, h_ten_clusters},
    {"set1", "half sorted, half random", 2, h_half_sorted},
    {"set1", "sorted + 5% random tail", 3, h_sorted_tail},
    {"set1", "reversed", 4, h_reversed},
    {"set1", "sawtooth", 5, h_sawtooth},
    {"set1", "shuffled sorted runs", 6, h_runs},
    {"set1", "gaussian", 7, h_gaussian},
    {"set1", "u^4 skew", 8, h_quadratic},
    {"set1", "zipf-like 1/u", 9, h_zipf},
    {"set1", "300 distinct", 10, h_300_distinct},
    {"set1", "200 distinct + 2% junk", 11, h_late_distinct},
    {"set1", "low 16 bits zero", 12, h_low_bits_zero},
    {"set1", "uniform, range 10n", 13, h_range_10n},
    {"set1", "jittered timestamps", 14, h_timestamps},
    {"set1", "90% one value", 15, h_mostly_one},
    {"set2", "three clusters 80/15/5", 0, f_three_clusters},
    {"set2", "log-uniform", 1, f_log_uniform},
    {"set2", "bimodal gaussian", 2, f_bimodal},
    {"set2", "interleaved up/down", 3, f_interleaved},
    {"set2", "organ pipe", 4, f_organ_pipe},
    {"set2", "sorted blocks reversed", 5, f_blocks_reversed},
    {"set2", "5000 distinct", 6, f_5000_distinct},
    {"set2", "257 distinct", 7, f_257_distinct},
    {"set2", "INT_MIN/MAX outliers", 8, f_extremes},
    {"set2", "multiples of 1000", 9, f_stride_1000},
    {"set2", "uniform, range 100n", 10, f_range_100n},
    {"set2", "sorted, 10% random", 11, f_every_tenth},
    {"set2", "random walk", 12, f_random_walk},
    {"set2", "pareto tail", 13, f_pareto},
    {"set2", "top-heavy 1-u^3", 14, f_top_heavy},
    {"set2", "200 distinct+2% mixed", 15, f_scattered_junk},
    {"set4", "uniform, 24 bits", 0, g_uniform_24},
    {"set4", "squared uniform", 1, g_squared},
    {"set4", "bell (3 uniforms)", 2, g_bell3},
    {"set4", "rotated sorted", 3, g_rotated},
    {"set4", "block shuffled", 4, g_block_shuffled},
    {"set4", "four rising, interleaved", 5, g_four_rising},
    {"set4", "descending runs", 6, g_descending_runs},
    {"set4", "half duplicates", 7, g_half_duplicates},
    {"set4", "signed, wide", 8, g_signed_wide},
    {"set4", "noisy staircase", 9, g_noisy_staircase},
    {"set4", "bit-reversed counter", 10, g_bit_reversed},
    {"set4", "cauchy tails", 11, g_cauchy},
    {"set5", "plateaus at random values", 0, s_plateaus},
    {"set5", "neighbours swapped", 1, s_pairs_swapped},
    {"set5", "triangle waves", 2, s_triangle_waves},
    {"set5", "two far bands", 3, s_two_bands},
    {"set5", "arcsine", 4, s_arcsine},
    {"set5", "up, then down from top", 5, s_up_then_down},
    {"set5", "seven rising, interleaved", 6, s_seven_rising},
    {"set5", "every 20th sorted", 7, s_every_20th_sorted},
    {"set5", "geometric", 8, s_geometric},
    {"set5", "half few, half random", 9, s_half_few_half_random},
    {"set5", "hashed counter", 10, s_hashed_counter},
    {"set5", "strided permutation", 11, s_strided_permutation},
    {"set6", "descending plateaus", 0, x_descending_plateaus},
    {"set6", "sorted and random, mixed", 1, x_sorted_and_random},
    {"set6", "powers of two", 2, x_powers_of_two},
    {"set6", "sorted, 1% zeros", 3, x_sorted_with_zeros},
    {"set6", "riffle of two halves", 4, x_riffle},
    {"set6", "band in the middle", 5, x_band_in_middle},
    {"set6", "weak band, 60%", 6, x_weak_band},
    {"set6", "squares mod a prime", 7, x_squares_mod_prime},
    {"set6", "blocks of 16 reversed", 8, x_blocks_of_16_reversed},
    {"set6", "drifting walk", 9, x_drifting_walk},
    {"set6", "99% one value", 10, x_ninety_nine_one_value},
    {"set6", "coarse grid", 11, x_coarse_grid},
    {"set7", "clock ticks", 0, y_epoch_ticks},
    {"set7", "jitter and swaps", 1, y_jitter},
    {"set7", "4096 narrow clusters", 2, y_warehouse},
    {"set7", "tagged pages", 3, y_tagged_pages},
    {"set7", "sparse flags", 4, y_sparse_flags},
    {"set7", "alternating blocks", 5, y_alternating_blocks},
    {"set7", "five rising streams", 6, y_five_streams},
    {"set7", "mirrored pairs", 7, y_mirrored},
    {"set7", "two sentinels", 8, y_sentinels},
    {"set7", "wrapping counter", 9, y_ring},
    {"set7", "mixed direction batches", 10, y_batches},
    {"set7", "expanding range", 11, y_funnels},
    {"set8", "jittered deadlines", 80, z_deadlines},
    {"set8", "13 shard sequences", 81, z_shards},
    {"set8", "missing readings", 82, z_missing},
    {"set8", "repeated runs", 83, z_runs},
    {"set8", "three page tags", 84, z_stripes},
    {"set8", "odd stride", 85, z_gaps},
    {"set8", "walk with resets", 86, z_delta},
    {"set8", "shuffled windows", 87, z_window},
    {"set8", "near powers of two", 88, z_powers},
    {"set8", "squares", 89, z_squares},
    {"set8", "local reversals", 90, z_inversions},
    {"set8", "recent repeats", 91, z_recent},
    {"set9", "seven unequal bands", 100, q_bands},
    {"set9", "delayed arrivals", 101, q_delays},
    {"set9", "ticket batches", 102, q_tickets},
    {"set9", "asymmetric tails", 103, q_dual},
    {"set9", "nested clusters", 104, q_tiers},
    {"set9", "descending with spikes", 105, q_spikes},
    {"set9", "ordered partitions", 106, q_partitioned},
    {"set9", "997 staircases", 107, q_stairs},
    {"set9", "moving and fixed bands", 108, q_moving},
    {"set9", "alternating masks", 109, q_floors},
    {"set9", "quadratic bursts", 110, q_bursts},
    {"set9", "single bit flips", 111, q_flips},
    {"set10", "growing catalog", 120, r_catalog},
    {"set10", "periodic returns", 121, r_returns},
    {"set10", "overlapping windows", 122, r_windows},
    {"set10", "343 colors", 123, r_colors},
    {"set10", "extreme pairs", 124, r_extreme},
    {"set10", "fading noise", 125, r_fade},
    {"set10", "gapped intervals", 126, r_holes},
    {"set10", "two up one down", 127, r_pingpong},
    {"set10", "perturbed plateaus", 128, r_duplicates},
    {"set10", "shrinking span", 129, r_spans},
    {"set10", "37 routes", 130, r_routes},
    {"set10", "rare page tag", 131, r_pagecold},
    {"set11", "variable holds", 140, t_holds},
    {"set11", "thermostat", 141, t_thermostat},
    {"set11", "noisy final segment", 142, t_transitions},
    {"set11", "seven beacons", 143, t_beacons},
    {"set11", "shuffled disk pages", 144, t_disks},
    {"set11", "falling steps", 145, t_reverse},
    {"set11", "unequal slopes", 146, t_caps},
    {"set11", "two dense islands", 147, t_bimodal},
    {"set11", "hot sentinel", 148, t_hot},
    {"set11", "copies of eleven", 149, t_cloned},
    {"set11", "23 stacks", 150, t_stacks},
    {"set11", "rotated fields", 151, t_rotated},
};
static const int INPUT_COUNT = (int)(sizeof(inputs) / sizeof(inputs[0]));

// ---- Measurement -----------------------------------------------------------

static double now_ms() {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

static int failures = 0;

// Best time of several rounds for each sort. The sorts take turns within a
// round, so a busy spell on the machine affects all of them.
static void measure(int input, int n, int rounds, double best[]) {
    // A single sort of a small array is too short to time, so small arrays
    // are sorted as several copies in a row and the time is divided.
    const int copies = rounds > 1 && n < 100000 ? 200000 / n + 1 : 1;
    std::vector<int> source(n), expected, work((size_t)n * copies);
    rng_state = 88172645463325252ULL + (uint64_t)inputs[input].seed;
    inputs[input].generate(source.data(), n);
    expected = source;
    std::sort(expected.begin(), expected.end());

    for (int s = 0; s < SORT_COUNT; s++) best[s] = 1e300;
    for (int round = 0; round < rounds; round++) {
        for (int j = 0; j < SORT_COUNT; j++) {
            int s = (round + j) % SORT_COUNT;
            for (int c = 0; c < copies; c++) memcpy(work.data() + (size_t)c * n, source.data(), (size_t)n * sizeof(int));
            double start = now_ms();
            for (int c = 0; c < copies; c++) sorts[s].sort(work.data() + (size_t)c * n, n);
            double elapsed = (now_ms() - start) / copies;
            if (elapsed < best[s]) best[s] = elapsed;
            if (round == 0 && memcmp(work.data() + (size_t)(copies - 1) * n, expected.data(), (size_t)n * sizeof(int)) != 0) {
                failures++;
                printf("WRONG OUTPUT: %s on %s, size %d\n", sorts[s].name, inputs[input].name, n);
            }
        }
    }
}

static void print_mean(const char *label, const double *log_sum, int count) {
    printf("%-24s %8s", label, "");
    for (int s = 1; s < SORT_COUNT; s++) printf(" %9.2fx", exp(log_sum[s] / count));
    printf("\n");
}

static const char *const set_names[] = {"tuning", "set3", "set1", "set2", "set4", "set5", "set6", "set7", "set8", "set9", "set10", "set11"};
static const int SET_COUNT = (int)(sizeof(set_names) / sizeof(set_names[0]));

static void run_size(int n, const bool *selected, bool check) {
#ifdef AHB_REPORT
    printf("\nn = %d, outer decisions and total resources\n", n);
    for (int set = 0; set < SET_COUNT; set++) {
        if (!selected[set]) continue;
        for (const auto &input : inputs) {
            if (strcmp(input.set, set_names[set])) continue;
            std::vector<int> data(n);
            rng_state = 88172645463325252ULL + (uint64_t)input.seed;
            input.generate(data.data(), n);
            max_depth = allocations = peak_bytes = failures_to_allocate = fallbacks = 0;
            reused = known_ranges = 0;
            printf("%-25s", input.name);
            AHB_Sort(data.data(), n);
            printf(" depth=%zu allocs=%zu peak=%zu reused=%zu known=%zu failed=%zu fallbacks=%zu\n",
                   max_depth, allocations, peak_bytes, reused, known_ranges, failures_to_allocate, fallbacks);
            if (depth || live_bytes || !std::is_sorted(data.begin(), data.end())) failures++;
        }
    }
    return;
#endif
    int rounds = n >= 1000000 ? 9 : 31;
    scratch.assign(n, 0);

    if (check) {
        int checked = 0;
        for (int set = 0; set < SET_COUNT; set++) {
            if (!selected[set]) continue;
            for (int in = 0; in < INPUT_COUNT; in++) {
                if (strcmp(inputs[in].set, set_names[set])) continue;
                double best[SORT_COUNT];
                measure(in, n, 1, best);
                checked++;
            }
        }
        printf("Checked %d sorts on %d inputs at n=%d\n", SORT_COUNT, checked, n);
        return;
    }
    printf("\nn = %d   (best of %d rounds; AHB in ms, then each sort's time / AHB's: above 1 means AHB is faster)\n", n, rounds);
    printf("%-24s %8s", "input", sorts[0].name);
    for (int s = 1; s < SORT_COUNT; s++) printf(" %10s", sorts[s].name);
    printf("\n");

    for (int set = 0; set < SET_COUNT; set++) {
        if (!selected[set]) continue;
        std::vector<double> log_sum(SORT_COUNT, 0.0);
        int measured = 0;
        for (int in = 0; in < INPUT_COUNT; in++) {
            if (strcmp(inputs[in].set, set_names[set]) != 0) continue;
            std::vector<double> best(SORT_COUNT);
            measure(in, n, rounds, best.data());
            printf("%-24s %8.4f", inputs[in].name, best[0]);
            for (int s = 1; s < SORT_COUNT; s++) {
                printf(" %9.2fx", best[s] / best[0]);
                log_sum[s] += log(best[s] / best[0]);
            }
            printf("\n");
            fflush(stdout);
            measured++;
        }
        char label[32];
        snprintf(label, sizeof(label), "  mean, %s", set_names[set]);
        print_mean(label, log_sum.data(), measured);
    }
}

int main(int argc, char **argv) {
    static const int default_sizes[] = {100000, 1000000, 5000000};
    bool selected[SET_COUNT] = {false};
    bool any_set = false, check = false;
    std::vector<int> sizes;
    for (int a = 1; a < argc; a++) {
        if (!strcmp(argv[a], "--check")) {
            check = true;
            continue;
        }
        int set = -1;
        if (strcmp(argv[a], "--set") == 0 && a + 1 < argc) {
            a++;
            for (int k = 0; k < SET_COUNT; k++) {
                if (strcmp(argv[a], set_names[k]) == 0) set = k;
            }
            if (strcmp(argv[a], "all") == 0) {
                for (int k = 0; k < SET_COUNT; k++) selected[k] = true;
                any_set = true;
                continue;
            }
        } else if (atoi(argv[a]) >= 1) {
            sizes.push_back(atoi(argv[a]));
            continue;
        }
        if (set < 0) {
            fprintf(stderr, "usage: %s [--check] [--set tuning|set1|set2|set3|set4|set5|set6|set7|set8|set9|set10|set11|all]... [size ...]\n", argv[0]);
            return 2;
        }
        selected[set] = any_set = true;
    }
    if (!any_set) selected[0] = selected[1] = true;  // tuning and set3
    if (sizes.empty()) sizes.assign(default_sizes, default_sizes + 3);
    for (int n : sizes) run_size(n, selected, check);
    if (failures) printf("\n%d outputs were WRONG\n", failures);
    return failures ? 1 : 0;
}
