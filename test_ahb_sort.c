// Correctness tests for ahb_sort.h: every case is checked against qsort,
// for all four element types.
// Build and run with `make test` (uses AddressSanitizer + UBSan).
//
// Four groups of checks: fixed patterns at fixed sizes, a subset of them on
// large arrays, randomly shaped inputs, and runs where chosen allocations
// inside the sort are made to fail.
//
// Test inputs are generated as 64-bit offsets from the smallest value of the
// element type. Offset order is the same as element order for every type, so
// one set of patterns covers signed and unsigned, 32-bit and 64-bit.

#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// ---- Allocation hooks ------------------------------------------------------
//
// ahb_sort.h is compiled with malloc and calloc redirected to these hooks, so
// a test can make chosen allocations inside the sort fail. Allocations made by
// the sort are numbered from 0; those numbered fail_first..fail_last fail.

static long allocation_index = 0;
static long fail_first = -1, fail_last = -1;
static long injected_failures = 0;

static int allocation_should_fail(void) {
    long index = allocation_index++;
    if (fail_first < 0 || index < fail_first || index > fail_last) return 0;
    injected_failures++;
    return 1;
}

static void *hooked_malloc(size_t size) {
    return allocation_should_fail() ? NULL : malloc(size);
}

static void *hooked_calloc(size_t count, size_t size) {
    return allocation_should_fail() ? NULL : calloc(count, size);
}

// Record the outer decision and make mismatched recursive calls or scratch
// lifetimes fail the suite. No state is stored in the library itself.
static struct {
    size_t depth, live, peak, max_depth;
    int crowded, fallback, failed, radix, bulk, buckets, compressed, diversity;
    size_t runs, rejected_at;
    int count_runs, sparse_runs, descending, write_four;
    size_t passes, partitions, sparse, sparse_tail, sparse_spill, spill_rejected;
    int merged, reversed, known_range, reused, stream_buckets, final_insertion;
} trace;

static void observe(const char *event, size_t value, size_t detail) {
    if (!strcmp(event, "enter")) {
        if (!trace.depth) memset(&trace, 0, sizeof(trace));
        if (++trace.depth > trace.max_depth) trace.max_depth = trace.depth;
    } else if (!strcmp(event, "leave")) {
        if (!trace.depth) abort();
        trace.depth--;
        if (!trace.depth && trace.live) abort();
    } else if (!strcmp(event, "allocate")) {
        trace.live += value;
        if (trace.live > trace.peak) trace.peak = trace.live;
    } else if (!strcmp(event, "release")) {
        if (value > trace.live) abort();
        trace.live -= value;
    } else if (!strcmp(event, "known_range")) {
        trace.known_range++;
    } else if (!strcmp(event, "reuse")) {
        if (value > detail) abort();
        trace.reused++;
    } else if (trace.depth == 1) {
        if (!strcmp(event, "runs")) trace.runs = detail;
        if (!strcmp(event, "runs_rejected")) trace.rejected_at = detail;
        if (!strcmp(event, "count_runs")) trace.count_runs++;
        if (!strcmp(event, "sparse_runs")) trace.sparse_runs++;
        if (!strcmp(event, "reverse")) trace.descending++;
        if (!strcmp(event, "write_four")) trace.write_four++;
        if (!strcmp(event, "sparse")) trace.sparse = detail;
        if (!strcmp(event, "sparse_tail")) trace.sparse_tail = detail;
        if (!strcmp(event, "sparse_spill")) trace.sparse_spill = detail;
        if (!strcmp(event, "spill_rejected")) trace.spill_rejected = detail;
        if (!strcmp(event, "stream_buckets")) trace.stream_buckets++;
        if (!strcmp(event, "final_insertion")) trace.final_insertion++;
        if (!strcmp(event, "crowded")) trace.crowded++;
        if (!strcmp(event, "fallback")) trace.fallback++;
        if (!strcmp(event, "allocation_failed")) trace.failed++;
        if (!strcmp(event, "diversity")) trace.diversity++;
        if (!strcmp(event, "radix")) {
            trace.radix++;
            trace.passes = detail;
        }
        if (!strcmp(event, "partition")) trace.partitions = detail;
        if (!strcmp(event, "merge_tail")) trace.merged++;
        if (!strcmp(event, "reverse_tail")) trace.reversed++;
        if (!strcmp(event, "bulk")) trace.bulk++;
        if (!strcmp(event, "buckets")) trace.buckets++;
        if (!strcmp(event, "compressed")) trace.compressed++;
    }
}

#define AHB_TRACE observe
#define malloc(size) hooked_malloc(size)
#define calloc(count, size) hooked_calloc(count, size)
#include "ahb_sort.h"
#undef malloc
#undef calloc
#undef AHB_TRACE

// Deterministic xorshift generator so failures reproduce on every platform
static uint64_t rng_state = 88172645463325252ULL;

static uint64_t next_u64(void) {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 7;
    rng_state ^= rng_state << 17;
    return rng_state;
}

static int compare_u64(const void *a, const void *b) {
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

// ---- Patterns --------------------------------------------------------------
//
// Each fills out[0..count) with offsets in [0, top], where top is the largest
// offset the element type can hold (UINT32_MAX or UINT64_MAX). For signed
// types, offset top / 2 + 1 is the value zero.

typedef void (*pattern)(uint64_t *out, size_t count, uint64_t top);

static void pat_small_range_at_bottom(uint64_t *out, size_t count, uint64_t top) {
    (void)top;
    for (size_t i = 0; i < count; i++) out[i] = next_u64() % 1000;
}

static void pat_small_range_around_middle(uint64_t *out, size_t count, uint64_t top) {
    uint64_t middle = top / 2 + 1;
    for (size_t i = 0; i < count; i++) out[i] = middle - 1000 + next_u64() % 2001;
}

static void pat_full_range(uint64_t *out, size_t count, uint64_t top) {
    for (size_t i = 0; i < count; i++) out[i] = next_u64() & top;
}

static void pat_upper_half(uint64_t *out, size_t count, uint64_t top) {
    uint64_t middle = top / 2 + 1;
    for (size_t i = 0; i < count; i++) out[i] = middle + (next_u64() & (top / 2));
    if (count > 1) {
        out[0] = top;
        out[count - 1] = middle;
    }
}

static void pat_extremes(uint64_t *out, size_t count, uint64_t top) {
    uint64_t middle = top / 2 + 1;
    uint64_t values[] = {0, 1, middle - 1, middle, middle + 1, top - 1, top};
    for (size_t i = 0; i < count; i++) out[i] = values[next_u64() % 7];
}

static void pat_two_values_far_apart(uint64_t *out, size_t count, uint64_t top) {
    for (size_t i = 0; i < count; i++) out[i] = (next_u64() & 1) ? top - 100 : 100;
}

// Large magnitude, tiny spread
static void pat_pair_at_top(uint64_t *out, size_t count, uint64_t top) {
    for (size_t i = 0; i < count; i++) out[i] = top - (next_u64() & 1);
}

static void pat_pair_at_bottom(uint64_t *out, size_t count, uint64_t top) {
    (void)top;
    for (size_t i = 0; i < count; i++) out[i] = next_u64() & 1;
}

static void pat_triple_near_top(uint64_t *out, size_t count, uint64_t top) {
    for (size_t i = 0; i < count; i++) out[i] = top - top / 4 + next_u64() % 3;
}

static void pat_single_low_outlier(uint64_t *out, size_t count, uint64_t top) {
    uint64_t middle = top / 2 + 1;
    for (size_t i = 0; i < count; i++) out[i] = middle + 7;
    if (count > 0) out[count - 1] = middle + 6;
}

static void pat_cluster_with_outlier(uint64_t *out, size_t count, uint64_t top) {
    for (size_t i = 0; i < count; i++) out[i] = next_u64() % 100;
    if (count > 0) out[count / 2] = top - top / 3;
}

// Built against the sort's sampling step: the 64 elements it samples are
// spread over the whole range, while every other element sits in one tight
// cluster. The sort then picks its evenly-spread strategy and has to back out
// of it when it finds the oversized bucket.
static void pat_cluster_hidden_from_sample(uint64_t *out, size_t count, uint64_t top) {
    uint64_t middle = top / 2 + 1;
    size_t step = count / 64;
    for (size_t i = 0; i < count; i++) {
        if (step == 0 || i % step == 0) {
            out[i] = next_u64() & top;
        } else {
            out[i] = middle + next_u64() % 50;
        }
    }
}

static void pat_powers_of_two(uint64_t *out, size_t count, uint64_t top) {
    unsigned bits = top == UINT32_MAX ? 32 : 64;
    for (size_t i = 0; i < count; i++) out[i] = (uint64_t)1 << (next_u64() % bits);
}

// 1000 distinct values over the whole range: repeats show up in the sort's
// sample, but there are too many distinct values for its sparse path
static void pat_thousand_distinct(uint64_t *out, size_t count, uint64_t top) {
    static uint64_t values[1000];
    for (size_t i = 0; i < 1000; i++) values[i] = next_u64() & top;
    for (size_t i = 0; i < count; i++) out[i] = values[next_u64() % 1000];
}

// Wide but heavily skewed towards the bottom of the range
static void pat_skewed(uint64_t *out, size_t count, uint64_t top) {
    for (size_t i = 0; i < count; i++) out[i] = (next_u64() & top) >> (next_u64() % 24);
}

// 99% of the values in a block of 1000, the rest anywhere
static void pat_tight_cluster(uint64_t *out, size_t count, uint64_t top) {
    uint64_t middle = top / 2 + 1;
    for (size_t i = 0; i < count; i++) {
        out[i] = next_u64() % 100 == 0 ? (next_u64() & top) : middle + next_u64() % 1000;
    }
}

// Ascending and widely spaced, with 1% of the elements swapped at random
static void pat_sorted_with_swaps(uint64_t *out, size_t count, uint64_t top) {
    uint64_t gap = count ? top / count : 1;
    for (size_t i = 0; i < count; i++) out[i] = i * gap;
    for (size_t k = 0; k < count / 100; k++) {
        size_t a = next_u64() % count, b = next_u64() % count;
        uint64_t t = out[a];
        out[a] = out[b];
        out[b] = t;
    }
}

// Ascending runs of 4096 elements, each starting at a random value
static void pat_sorted_runs(uint64_t *out, size_t count, uint64_t top) {
    uint64_t base = 0;
    for (size_t i = 0; i < count; i++) {
        if (i % 4096 == 0) base = next_u64() & (top / 2);
        out[i] = base + (i % 4096) * 16;
    }
}

// Wide, skewed towards the bottom, and at most 30 bits whatever the type:
// the product of two random 15-bit numbers
static void pat_skewed_30_bits(uint64_t *out, size_t count, uint64_t top) {
    (void)top;
    for (size_t i = 0; i < count; i++) out[i] = (next_u64() & 0x7FFF) * (next_u64() & 0x7FFF);
}

// Random 30-bit values with the low 11 bits clear
static void pat_low_bits_clear(uint64_t *out, size_t count, uint64_t top) {
    (void)top;
    for (size_t i = 0; i < count; i++) out[i] = next_u64() & 0x3FFFF800;
}

// Even positions rise and odd positions fall, over the same 30-bit range
static void pat_interleaved_up_down(uint64_t *out, size_t count, uint64_t top) {
    (void)top;
    const uint64_t scale = 0x3FFFFFFF / (count + 1);
    for (size_t i = 0; i < count; i++) out[i] = (i & 1) ? (count - i) * scale : i * scale;
}

// Three rising sequences taking turns, each in its own third of 30 bits
static void pat_three_rising(uint64_t *out, size_t count, uint64_t top) {
    (void)top;
    const uint64_t third = 0x3FFFFFFF / 3, scale = third / (count + 1);
    for (size_t i = 0; i < count; i++) out[i] = (i % 3) * third + i * scale;
}

// A zigzag: eight rising and eight falling stretches over 30 bits
static void pat_zigzag(uint64_t *out, size_t count, uint64_t top) {
    (void)top;
    const size_t stretch = count / 16 + 1;
    const uint64_t scale = 0x3FFFFFFF / stretch;
    for (size_t i = 0; i < count; i++) {
        size_t place = i % stretch;
        out[i] = ((i / stretch) & 1 ? stretch - place : place) * scale;
    }
}

// Descending runs of 1000 elements, each starting at a random 30-bit value
static void pat_descending_runs(uint64_t *out, size_t count, uint64_t top) {
    (void)top;
    uint64_t base = 0;
    for (size_t i = 0; i < count; i++) {
        if (i % 1000 == 0) base = 10000 + (next_u64() & 0x3FFFFFFF);
        out[i] = base - (i % 1000) * 10;
    }
}

// A counter with its 20 low bits reversed, times 200: looks random to a
// sample, yet neighbours share their low bits
static void pat_bit_reversed(uint64_t *out, size_t count, uint64_t top) {
    (void)top;
    for (size_t i = 0; i < count; i++) {
        uint64_t x = i, reversed = 0;
        for (int k = 0; k < 20; k++) {
            reversed = (reversed << 1) | (x & 1);
            x >>= 1;
        }
        out[i] = reversed * 200;
    }
}

// Values crowding round the middle of a 30-bit range with long tails on both
// sides: the distance from the middle is a random number of random bits
static void pat_heavy_tails(uint64_t *out, size_t count, uint64_t top) {
    (void)top;
    for (size_t i = 0; i < count; i++) {
        uint64_t distance = (next_u64() & 0x1FFFFFFF) >> (next_u64() % 29);
        out[i] = (next_u64() & 1) ? 0x20000000 + distance : 0x20000000 - distance;
    }
}

// One element in three has the same value, the rest are random 30-bit values
static void pat_third_one_value(uint64_t *out, size_t count, uint64_t top) {
    (void)top;
    for (size_t i = 0; i < count; i++) out[i] = next_u64() % 3 == 0 ? 123456789 : next_u64() & 0x3FFFFFFF;
}

// Ascending in steps of 64 with each element up to ten places out of position
static void pat_nearly_sorted_wide(uint64_t *out, size_t count, uint64_t top) {
    (void)top;
    for (size_t i = 0; i < count; i++) out[i] = i * 64 + next_u64() % 640;
}

// Ascending overall with each element up to 64 places out of position
static void pat_locally_shuffled(uint64_t *out, size_t count, uint64_t top) {
    (void)top;
    for (size_t i = 0; i < count; i++) out[i] = i * 100 + next_u64() % 6400;
}

// 99% of the elements in a range of 1000, the rest anywhere in 30 bits
static void pat_bulk_and_outliers(uint64_t *out, size_t count, uint64_t top) {
    (void)top;
    for (size_t i = 0; i < count; i++) out[i] = next_u64() % 100 == 0 ? next_u64() & 0x3FFFFFFF : next_u64() % 1000;
}

// 95% of the elements in a band of 200 values in the middle of a 30-bit
// range, the rest anywhere in it: outsiders on both sides of the band
static void pat_band_in_middle(uint64_t *out, size_t count, uint64_t top) {
    (void)top;
    for (size_t i = 0; i < count; i++) {
        out[i] = next_u64() % 20 == 0 ? next_u64() & 0x3FFFFFFF : 0x20000000 + next_u64() % 200;
    }
}

// Nine elements in ten have the same value
static void pat_mostly_one_value(uint64_t *out, size_t count, uint64_t top) {
    (void)top;
    for (size_t i = 0; i < count; i++) out[i] = next_u64() % 10 ? 42 : next_u64() & 0x3FFFFFFF;
}

// Random 30-bit values, except at the 64 places the sort samples, which all
// hold values from one narrow band: the sample promises a dense bulk that is
// not there
static void pat_band_only_in_sample(uint64_t *out, size_t count, uint64_t top) {
    (void)top;
    const size_t step = count / 64 ? count / 64 : 1;
    for (size_t i = 0; i < count; i++) out[i] = i % step == 0 ? 0x20000000 + i % 100 : next_u64() & 0x3FFFFFFF;
}

// Rising over the first half and falling over the second
static void pat_organ_pipe(uint64_t *out, size_t count, uint64_t top) {
    const uint64_t scale = top / (count + 1);
    for (size_t i = 0; i < count; i++) out[i] = (i < count / 2 ? i : count - i) * scale;
}

// Ascending, with every tenth element replaced by a random value
static void pat_sorted_tenth_random(uint64_t *out, size_t count, uint64_t top) {
    const uint64_t scale = top / (count + 1);
    for (size_t i = 0; i < count; i++) out[i] = i % 10 == 3 ? next_u64() & top : i * scale;
}

// Ascending and bunched towards the bottom of the range, with 1% of the
// elements swapped at random
static void pat_sorted_skewed_with_swaps(uint64_t *out, size_t count, uint64_t top) {
    for (size_t i = 0; i < count; i++) {
        double x = (double)(i + 1) / (double)(count + 1);
        out[i] = (uint64_t)(x * x * x * x * (double)(top / 2));
    }
    for (size_t k = 0; k < count / 100; k++) {
        size_t a = next_u64() % count, b = next_u64() % count;
        uint64_t t = out[a];
        out[a] = out[b];
        out[b] = t;
    }
}

// 200 distinct values, then 2% of unrelated values at the very end: the
// sort's sparse path gets almost all the way through before giving up
static void pat_late_surprise(uint64_t *out, size_t count, uint64_t top) {
    uint64_t values[200];
    for (size_t i = 0; i < 200; i++) values[i] = next_u64() & top;
    for (size_t i = 0; i < count; i++) {
        out[i] = i < count - count / 50 ? values[next_u64() % 200] : (next_u64() & top);
    }
}

static void pat_all_equal(uint64_t *out, size_t count, uint64_t top) {
    for (size_t i = 0; i < count; i++) out[i] = top / 2 + 43;
}

static void pat_sorted(uint64_t *out, size_t count, uint64_t top) {
    uint64_t middle = top / 2 + 1;
    for (size_t i = 0; i < count; i++) out[i] = middle + i;
}

static void pat_reversed(uint64_t *out, size_t count, uint64_t top) {
    uint64_t middle = top / 2 + 1;
    for (size_t i = 0; i < count; i++) out[i] = middle + (count - i);
}

static void pat_nearly_sorted(uint64_t *out, size_t count, uint64_t top) {
    uint64_t middle = top / 2 + 1;
    for (size_t i = 0; i < count; i++) out[i] = middle + i + next_u64() % 10;
}

// Exactly 2 * count possible values, straddling zero for signed types:
// the widest range that takes the counting path
static void pat_range_twice_count(uint64_t *out, size_t count, uint64_t top) {
    uint64_t low = top / 2 + 1 - count;
    for (size_t i = 0; i < count; i++) out[i] = low + next_u64() % (2 * (uint64_t)count);
    if (count > 1) {
        out[0] = low + 2 * (uint64_t)count - 1;
        out[count - 1] = low;
    }
}

// One wider than that: the narrowest range that takes the bucket path
static void pat_range_twice_count_plus_one(uint64_t *out, size_t count, uint64_t top) {
    pat_range_twice_count(out, count, top);
    if (count > 1) out[0] += 1;
}

static const struct {
    const char *name;
    pattern fill;
} patterns[] = {
    {"small range at bottom", pat_small_range_at_bottom},
    {"small range around middle", pat_small_range_around_middle},
    {"full range", pat_full_range},
    {"upper half", pat_upper_half},
    {"extremes", pat_extremes},
    {"two values far apart", pat_two_values_far_apart},
    {"pair at top", pat_pair_at_top},
    {"pair at bottom", pat_pair_at_bottom},
    {"triple near top", pat_triple_near_top},
    {"single low outlier", pat_single_low_outlier},
    {"cluster with outlier", pat_cluster_with_outlier},
    {"powers of two", pat_powers_of_two},
    {"cluster hidden from sample", pat_cluster_hidden_from_sample},
    {"all equal", pat_all_equal},
    {"1000 distinct", pat_thousand_distinct},
    {"skewed", pat_skewed},
    {"tight cluster", pat_tight_cluster},
    {"sorted with swaps", pat_sorted_with_swaps},
    {"sorted runs", pat_sorted_runs},
    {"organ pipe", pat_organ_pipe},
    {"sorted, every tenth random", pat_sorted_tenth_random},
    {"skewed, 30 bits", pat_skewed_30_bits},
    {"low bits clear", pat_low_bits_clear},
    {"interleaved up and down", pat_interleaved_up_down},
    {"three rising sequences", pat_three_rising},
    {"zigzag", pat_zigzag},
    {"band in the middle", pat_band_in_middle},
    {"mostly one value", pat_mostly_one_value},
    {"band only in the sample", pat_band_only_in_sample},
    {"descending runs", pat_descending_runs},
    {"bit-reversed counter", pat_bit_reversed},
    {"heavy tails", pat_heavy_tails},
    {"one third one value", pat_third_one_value},
    {"nearly sorted, wide", pat_nearly_sorted_wide},
    {"locally shuffled", pat_locally_shuffled},
    {"bulk and outliers", pat_bulk_and_outliers},
    {"sorted, skewed, with swaps", pat_sorted_skewed_with_swaps},
    {"late surprise", pat_late_surprise},
    {"already sorted", pat_sorted},
    {"reversed", pat_reversed},
    {"nearly sorted", pat_nearly_sorted},
    {"range == 2 * count", pat_range_twice_count},
    {"range == 2 * count + 1", pat_range_twice_count_plus_one},
};

static const size_t counts[] = {0, 1, 2, 3, 15, 16, 17, 18, 19, 20, 33, 100,
                                1000, 1023, 1024, 1025, 10000, 200000};

// Arrays of more than 2^21 elements switch to fewer, larger buckets, so these
// patterns also run at sizes below and above that limit.
static const struct {
    const char *name;
    pattern fill;
} large_patterns[] = {
    {"full range", pat_full_range},
    {"upper half", pat_upper_half},
    {"1000 distinct", pat_thousand_distinct},
    {"skewed", pat_skewed},
    {"tight cluster", pat_tight_cluster},
    {"sorted with swaps", pat_sorted_with_swaps},
    {"sorted runs", pat_sorted_runs},
    {"organ pipe", pat_organ_pipe},
    {"sorted, every tenth random", pat_sorted_tenth_random},
    {"skewed, 30 bits", pat_skewed_30_bits},
    {"low bits clear", pat_low_bits_clear},
    {"interleaved up and down", pat_interleaved_up_down},
    {"three rising sequences", pat_three_rising},
    {"zigzag", pat_zigzag},
    {"band in the middle", pat_band_in_middle},
    {"mostly one value", pat_mostly_one_value},
    {"band only in the sample", pat_band_only_in_sample},
    {"descending runs", pat_descending_runs},
    {"bit-reversed counter", pat_bit_reversed},
    {"heavy tails", pat_heavy_tails},
    {"one third one value", pat_third_one_value},
    {"nearly sorted, wide", pat_nearly_sorted_wide},
    {"locally shuffled", pat_locally_shuffled},
    {"bulk and outliers", pat_bulk_and_outliers},
    {"sorted, skewed, with swaps", pat_sorted_skewed_with_swaps},
    {"late surprise", pat_late_surprise},
    {"nearly sorted", pat_nearly_sorted},
    {"cluster hidden from sample", pat_cluster_hidden_from_sample},
    {"range == 2 * count", pat_range_twice_count},
    {"extremes", pat_extremes},
    {"reversed", pat_reversed},
};

static const size_t large_counts[] = {300000, 2500000};

// ---- Per-type checks -------------------------------------------------------

// Defines check_<suffix>: builds an array of TYPE from the offsets, sorts it,
// and compares it with the array built from the already sorted offsets.
// LOWEST is the smallest value of TYPE; UTYPE is its unsigned counterpart.
#define DEFINE_CHECK(SUFFIX, TYPE, UTYPE, LOWEST)                                  \
    static int check_##SUFFIX(const uint64_t *offsets, const uint64_t *sorted,     \
                              size_t count) {                                      \
        size_t bytes = count * sizeof(TYPE);                                       \
        TYPE *actual = malloc(bytes + 1), *expected = malloc(bytes + 1);           \
        if (!actual || !expected) {                                                \
            fprintf(stderr, "out of memory\n");                                    \
            exit(2);                                                               \
        }                                                                          \
        for (size_t i = 0; i < count; i++) {                                       \
            actual[i] = (TYPE)((UTYPE)(LOWEST) + (UTYPE)offsets[i]);               \
            expected[i] = (TYPE)((UTYPE)(LOWEST) + (UTYPE)sorted[i]);              \
        }                                                                          \
        ahb_sort_##SUFFIX(actual, count);                                          \
        int ok = memcmp(actual, expected, bytes) == 0;                             \
        free(actual);                                                              \
        free(expected);                                                            \
        return ok;                                                                 \
    }

DEFINE_CHECK(i32, int32_t, uint32_t, INT32_MIN)
DEFINE_CHECK(u32, uint32_t, uint32_t, 0)
DEFINE_CHECK(i64, int64_t, uint64_t, INT64_MIN)
DEFINE_CHECK(u64, uint64_t, uint64_t, 0)

static const struct {
    const char *name;
    uint64_t top;
    int (*check)(const uint64_t *offsets, const uint64_t *sorted, size_t count);
} types[] = {
    {"i32", UINT32_MAX, check_i32},
    {"u32", UINT32_MAX, check_u32},
    {"i64", UINT64_MAX, check_i64},
    {"u64", UINT64_MAX, check_u64},
};

// ---- Randomly shaped inputs ------------------------------------------------

// Random count, random width of the value range (from 1 bit to the full
// type), a random position for that range, and sometimes only a few distinct
// values.
static size_t fill_random_shape(uint64_t *out, size_t capacity, uint64_t top) {
    unsigned bits = top == UINT32_MAX ? 32 : 64;
    size_t count = next_u64() % (capacity + 1);
    unsigned width_bits = 1 + (unsigned)(next_u64() % bits);
    uint64_t width_mask = width_bits == 64 ? UINT64_MAX : (((uint64_t)1 << width_bits) - 1);
    uint64_t base = (next_u64() & top) & ~width_mask;

    uint64_t palette[8];
    for (int k = 0; k < 8; k++) palette[k] = base | (next_u64() & width_mask);
    int few_distinct = next_u64() % 4 == 0;

    for (size_t i = 0; i < count; i++) {
        out[i] = few_distinct ? palette[next_u64() % 8] : (base | (next_u64() & width_mask));
    }
    return count;
}

// ---- Allocation failures ---------------------------------------------------

// Patterns that between them reach the counting path, the bucket path and
// recursion into a large bucket
static const pattern allocation_patterns[] = {
    pat_small_range_at_bottom,
    pat_full_range,
    pat_cluster_with_outlier,
    pat_powers_of_two,
    pat_thousand_distinct,
    pat_skewed_30_bits,
    pat_band_in_middle,
};

// AHB_Sort(int *, int) is the original entry point; check it still works,
// including sizes that are zero or negative.
static int check_legacy_entry_point(void) {
    enum { COUNT = 5000 };
    static int actual[COUNT], expected[COUNT];
    for (int i = 0; i < COUNT; i++) {
        actual[i] = (int)(uint32_t)next_u64();
        expected[i] = actual[i];
    }
    uint64_t sorted[COUNT];
    for (int i = 0; i < COUNT; i++) sorted[i] = (uint64_t)((uint32_t)expected[i] - (uint32_t)INT_MIN);
    qsort(sorted, COUNT, sizeof(uint64_t), compare_u64);
    for (int i = 0; i < COUNT; i++) expected[i] = (int)((uint32_t)INT_MIN + (uint32_t)sorted[i]);

    AHB_Sort(actual, COUNT);
    int ok = memcmp(actual, expected, sizeof(actual)) == 0;

    int untouched[3] = {3, 1, 2};
    AHB_Sort(untouched, 0);
    AHB_Sort(untouched, -5);
    ok = ok && untouched[0] == 3 && untouched[1] == 1 && untouched[2] == 2;
    return ok;
}

// Exercise exact and exceeded run limits, dense and sparse run counting,
// and zero to three remaining output slots after the last four-key store.
static int check_repeated(int *checks) {
    enum { N = 8192 };
    static uint64_t input[N], sorted[N];
    int failures = 0;
    for (size_t t = 0; t < sizeof(types) / sizeof(*types); t++) {
        const uint64_t top = types[t].top, stride = (top / 131) | 1;
        for (int shape = 0; shape < 10; shape++) {
            for (size_t i = 0; i < N; i++) {
                switch (shape) {
                case 0: input[i] = top - i / 17; break;
                case 1: case 2: input[i] = ((i / 64 * 37) % 127) * stride; break;
                case 3: input[i] = ((i / 8 * 37) % 31) * stride; break;
                case 4: input[i] = top - ((i / 8 * 37) % 101); break;
                case 5: input[i] = top - (((i / 8 * 37) % 3079) << 16); break;
                default:
                    // Leave a gap before the last key and an exact tail.
                    input[i] = top - 6000 + (i * 197 % 4001);
                    break;
                }
            }
            if (shape == 2) input[N - 1] = top;
            if (shape >= 6) {
                size_t last = shape == 6 ? 4 : (size_t)shape - 6;
                for (size_t i = N - last; i < N; i++) input[i] = top;
            }
            memcpy(sorted, input, sizeof(input));
            qsort(sorted, N, sizeof(*sorted), compare_u64);
            long allocations = 0;
            for (long fail = -1; fail < allocations; fail++) {
                allocation_index = 0;
                long before = injected_failures;
                fail_first = fail_last = fail;
                int ok = types[t].check(input, sorted, N);
                fail_first = fail_last = -1;
                if (fail == -1) {
                    allocations = allocation_index;
                    if (shape == 0) ok = ok && trace.descending && !allocations;
                    if (shape == 1) ok = ok && trace.runs == N / 64 && allocations == 1;
                    if (shape == 2) ok = ok && trace.rejected_at == N - 1 && !trace.runs;
                    if (shape == 3) ok = ok && trace.rejected_at == 256 && trace.sparse_runs && trace.sparse == 31;
                    if (shape == 4) ok = ok && trace.count_runs && !trace.compressed;
                    if (shape == 5) ok = ok && trace.count_runs && trace.compressed && trace.write_four;
                    if (shape >= 6) ok = ok && trace.write_four;
                } else {
                    ok = ok && injected_failures > before;
                }
                (*checks)++;
                if (!ok) {
                    failures++;
                    printf("FAIL: %s repeated shape=%d fail=%ld runs=%zu rejected=%zu dense=%d sparse=%zu four=%d\n",
                           types[t].name, shape, fail, trace.runs, trace.rejected_at,
                           trace.count_runs, trace.sparse, trace.write_four);
                }
            }
        }
    }
    return failures;
}

// Exercise sparse capacity, the half-array merge boundary and a sample
// that admits both exactly enough exceptions and one too many.
static int check_sparse(int *checks) {
    enum { N = 32768, LIMIT = N / 16 };
    static uint64_t input[N], sorted[N];
    int failures = 0;
    for (size_t t = 0; t < sizeof(types) / sizeof(*types); t++) {
        const uint64_t top = types[t].top, step = (top / 513) | 1;
        for (int shape = 0; shape < 8; shape++) {
            size_t n = shape == 0 ? 4096 : shape == 1 ? 10240 : N;
            size_t keys = shape == 0 ? 256 : shape == 1 ? 320 : 512;
            for (size_t i = 0; i < n; i++) {
                size_t k = (37 * i + 19 * ((i / keys) % 8)) % keys;
                input[i] = k * step + step / 2;
            }
            if (shape == 3) input[n - 1] = 0;
            if (shape == 4 || shape == 5) {
                // Both extremes and ties with the counted prefix.
                size_t start = n / 2 - (shape == 5);
                for (size_t i = start; i < n; i++) {
                    if ((i - start) % 3 != 2) input[i] = i % 2 ? top : 0;
                }
            }
            if (shape >= 6) {
                for (size_t j = 0; j < LIMIT + (shape == 7); j++)
                    input[4096 + 13 * j] = j % 2 ? top - j : j;
            }
            memcpy(sorted, input, n * sizeof(*input));
            qsort(sorted, n, sizeof(*sorted), compare_u64);
            long allocations = 0;
            for (long fail = -1; fail < allocations; fail++) {
                allocation_index = 0;
                const long before = injected_failures;
                fail_first = fail_last = fail;
                int ok = types[t].check(input, sorted, n);
                fail_first = fail_last = -1;
                if (fail == -1) {
                    allocations = allocation_index;
                    if (shape <= 2) ok = ok && trace.sparse == keys;
                    if (shape == 3) ok = ok && trace.sparse_tail == 1;
                    if (shape == 4) ok = ok && trace.sparse_tail == n / 2 && !trace.sparse_spill;
                    if (shape == 5) ok = ok && !trace.sparse_tail && !trace.spill_rejected;
                    if (shape == 6) ok = ok && trace.sparse_tail == LIMIT && trace.sparse_spill == LIMIT;
                    if (shape == 7) ok = ok && !trace.sparse_tail && trace.spill_rejected == LIMIT + 1;
                } else {
                    ok = ok && injected_failures > before;
                }
                (*checks)++;
                if (!ok) {
                    failures++;
                    printf("FAIL: %s sparse shape=%d fail=%ld keys=%zu tail=%zu spill=%zu rejected=%zu\n",
                           types[t].name, shape, fail, trace.sparse, trace.sparse_tail,
                           trace.sparse_spill, trace.spill_rejected);
                }
            }
        }
    }
    return failures;
}

// Exercise sibling reuse, resizing, overlapping lifetimes at multiple
// depths and gaps between children that write directly to their destination.
static int check_bucket_workspace(int *checks) {
    enum { N = 1000 };
    uint64_t input[N], sorted[N];
    int failures = 0;
    for (size_t t = 0; t < sizeof(types) / sizeof(*types); t++) {
        const uint64_t top = types[t].top;
        for (int shape = 0; shape < 3; shape++) {
            for (size_t i = 0; i < N; i++) {
                if (shape == 0) {
                    // Three dense 256-slot buckets and intervening singletons.
                    input[i] = top - 110000 + (i < 900 ? 8192 + (i % 3) * 32768 + (i * 73 % 256)
                                                       : (i - 900) * 1100);
                } else if (shape == 1) {
                    // Sparse children with two concentrations in each one.
                    size_t group = i < 160 ? 0 : i < 440 ? 1 : 2;
                    input[i] = group * 60000000 + (i % 2) * 100000 + (i * 53 % 431);
                } else {
                    input[i] = (i ^ 1) * 1000;
                }
            }
            if (shape < 2) input[N - 1] = shape == 0 ? top : 130000000;
            memcpy(sorted, input, sizeof(input));
            qsort(sorted, N, sizeof(*sorted), compare_u64);
            long allocations = 0;
            for (long fail = -1; fail <= allocations; fail++) {
                allocation_index = 0;
                const long before = injected_failures;
                // Fail each allocation separately, then every allocation
                // after the root to exercise the in-place fallback.
                fail_first = fail == allocations ? 1 : fail;
                fail_last = fail == allocations ? LONG_MAX : fail;
                int ok = types[t].check(input, sorted, N);
                fail_first = fail_last = -1;
                if (fail == -1) {
                    allocations = allocation_index;
                    ok = ok && trace.buckets;
                    if (shape == 0) ok = ok && trace.known_range == 3 && trace.reused == 2 && allocations == 2;
                    if (shape == 1) ok = ok && trace.max_depth >= 3 && trace.reused;
                    if (shape == 2) ok = ok && trace.final_insertion && allocations == 1;
                } else if (fail < allocations || allocations > 1) {
                    ok = ok && injected_failures > before;
                }
                (*checks)++;
                if (!ok) {
                    failures++;
                    printf("FAIL: %s workspace shape=%d fail=%ld depth=%zu allocs=%ld known=%d reused=%d\n",
                           types[t].name, shape, fail, trace.max_depth, allocation_index, trace.known_range, trace.reused);
                }
            }
        }
    }
    return failures;
}

// Exercise the actual dispatch thresholds, including the first failed
// allocation. Independent generator state keeps other pattern seeds stable.
static int check_routes(int *checks) {
    const size_t capacity = AHB_SMALL_DIGITS ? (1u << 22) : (1u << 21) + 64;
    uint64_t *a = malloc(capacity * sizeof(*a)), *sorted = malloc(capacity * sizeof(*sorted));
    if (!a || !sorted) exit(2);
    int failures = 0;
    const uint64_t saved = rng_state;
    enum { HASHED, MIXED, TAGGED, STRAY, WIDE, PARTITION, TAIL, PEAK, BATCH, BANDS, UNEVEN, FULL, FIXED, ALTERNATING, STREAM, TIGHT };
    static const struct {
        int kind;
        unsigned bits;
        size_t n, passes;
    } cases[] = {
        {HASHED, 31, 100000, 3}, {MIXED, 31, 100000, 3},
        {TAGGED, 0, 100001, 0}, {STRAY, 0, 100001, 0},
        {WIDE, 34, 65535, 0}, {WIDE, 34, 65536, 4}, {WIDE, 44, 65537, 4},
        {WIDE, 45, 1048575, 0}, {WIDE, 45, 1048576, 5}, {WIDE, 55, 1048577, AHB_SMALL_DIGITS ? 6 : 5},
        {WIDE, 56, 1048576, 6}, {WIDE, 64, 1048577, AHB_SMALL_DIGITS ? 7 : 6},
        {TAIL, 0, 1024, 0}, {TAIL, 0, 65535, 0}, {PEAK, 0, 10001, 0},
        {BATCH, 0, 100000, 3}, {BANDS, 0, 100000, 3}, {UNEVEN, 0, 100000, 2},
        {FULL, 32, 1048576, 3},
        {FIXED, 0, 1000000, 0}, {ALTERNATING, 0, 100000, 3},
        {WIDE, 44, 1048576, AHB_SMALL_DIGITS ? 5 : 4},
        {STREAM, 0, (1u << 21) + 64, 0}, {TIGHT, 0, 100000, 3},
#if AHB_SMALL_DIGITS
        {PARTITION, 64, 1u << 22, 7},
#endif
    };
    for (size_t c = 0; c < sizeof(cases) / sizeof(*cases); c++) {
        const size_t n = cases[c].n;
        const int kind = cases[c].kind;
        for (size_t t = 0; t < sizeof(types) / sizeof(*types); t++) {
            if ((kind == WIDE || kind == PARTITION) && types[t].top == UINT32_MAX) continue;
            const unsigned shift = types[t].top == UINT32_MAX ? 16 : 48;
            rng_state = 88172645463325252ULL + c;
            for (size_t i = 0; i < n; i++) {
                if (kind == HASHED) a[i] = ((uint32_t)i * 2654435761u) >> 1;
                else if (kind == MIXED) a[i] = next_u64() % 3 ? next_u64() >> 33 : 42;
                else if (kind == WIDE || kind == FULL) a[i] = next_u64() >> (64 - cases[c].bits);
                else if (kind == PARTITION) {
                    // Empty high buckets and a constant middle digit change copy parity.
                    a[i] = next_u64() & ~(UINT64_C(1) << 57);
                    if (a[i] >> 63) a[i] &= ~(UINT64_C(1023) << 20);
                } else if (kind == TAIL) a[i] = i < n - n / 8 ? i + n : next_u64() % (n * 2);
                else if (kind == PEAK) a[i] = i < n / 2 ? i : 3 * n - i;
                else if (kind == BATCH) a[i] = (i % 1000) * 1000000 + next_u64() % 1000;
                else if (kind == BANDS) a[i] = (i % 2) * 1000000000 + next_u64() % 1500000;
                else if (kind == UNEVEN) a[i] = next_u64() % 100000;
                else if (kind == FIXED) a[i] = ((uint64_t)i * 7919 % n) * 400;
                else if (kind == STREAM) a[i] = ((i & 1) * (n / 2) + i / 2) * 100 + next_u64() % 300;
                else if (kind == TIGHT) a[i] = (next_u64() % 50000) + (i % 3 ? 1000000000 : 0);
                else if (kind == ALTERNATING) a[i] = i & 1 ? next_u64() >> 33 : i * 200;
                else a[i] = ((next_u64() & 65535) << shift) | 123;
            }
            if (kind == TAIL) a[n - n / 8] = 0;
            if (kind == UNEVEN) a[1] = 170000;
            if (kind == STRAY) a[7] ^= 1; // not at a sample position
            if (kind == WIDE) {
                a[1] = 0;
                a[n - 1] = UINT64_MAX >> (64 - cases[c].bits);
            }
            memcpy(sorted, a, n * sizeof(*a));
            qsort(sorted, n, sizeof(*sorted), compare_u64);
            for (int fail = 0; fail <= 1; fail++) {
                allocation_index = 0;
                fail_first = fail ? 0 : -1;
                fail_last = fail ? LONG_MAX : -1;
                int ok = types[t].check(a, sorted, n);
                fail_first = fail_last = -1;
                if (kind == PEAK) ok = ok && trace.reversed && !allocation_index;
                else if (fail) ok = ok && trace.failed && trace.fallback;
                else if (kind == TAIL) ok = ok && trace.merged;
                else if (kind == PARTITION) ok = ok && trace.partitions == 512 && trace.passes == cases[c].passes && allocation_index == 1;
                else if (kind == STREAM) ok = ok && trace.stream_buckets && trace.final_insertion && allocation_index == 1;
                else if (kind == TAGGED) ok = ok && trace.compressed;
                else if (kind == STRAY) ok = ok && !trace.compressed;
                else if (!cases[c].passes) ok = ok && trace.buckets;
                else ok = ok && trace.passes == cases[c].passes && !trace.crowded;
                if (!fail && kind == MIXED) ok = ok && trace.diversity;
                (*checks)++;
                if (!ok) {
                    failures++;
                    printf("FAIL: %s case %zu n=%zu fail=%d passes=%zu\n",
                           types[t].name, c, n, fail, trace.passes);
                }
            }
        }
    }
    rng_state = saved;
    free(a);
    free(sorted);
    return failures;
}

int main(void) {
    int failures = 0, checks = 0;

    failures += check_repeated(&checks);
    failures += check_sparse(&checks);
    failures += check_bucket_workspace(&checks);
    failures += check_routes(&checks);
    checks++;
    if (ahb_workspace_size(SIZE_MAX / 4 + 1, 4, 1, 4) ||
        ahb_workspace_size(1, 4, SIZE_MAX / 16 + 1, 16) ||
        ahb_workspace_size(SIZE_MAX / 8, 8, 1, 8) ||
        ahb_workspace_size(SIZE_MAX / 8, 8, 7, 1) != SIZE_MAX) {
        failures++;
        puts("FAIL: workspace size arithmetic");
    }

    for (size_t t = 0; t < sizeof(types) / sizeof(types[0]); t++) {
        for (size_t p = 0; p < sizeof(patterns) / sizeof(patterns[0]); p++) {
            for (size_t c = 0; c < sizeof(counts) / sizeof(counts[0]); c++) {
                size_t count = counts[c];
                size_t bytes = count * sizeof(uint64_t);
                uint64_t *offsets = malloc(bytes + 1), *sorted = malloc(bytes + 1);
                if (!offsets || !sorted) {
                    fprintf(stderr, "out of memory\n");
                    return 2;
                }

                patterns[p].fill(offsets, count, types[t].top);
                memcpy(sorted, offsets, bytes);
                qsort(sorted, count, sizeof(uint64_t), compare_u64);

                checks++;
                if (!types[t].check(offsets, sorted, count)) {
                    failures++;
                    printf("FAIL: %s, %s, count %zu\n", types[t].name, patterns[p].name, count);
                }

                free(offsets);
                free(sorted);
            }
        }
    }

    // Large arrays
    for (size_t t = 0; t < sizeof(types) / sizeof(types[0]); t++) {
        for (size_t p = 0; p < sizeof(large_patterns) / sizeof(large_patterns[0]); p++) {
            for (size_t c = 0; c < sizeof(large_counts) / sizeof(large_counts[0]); c++) {
                size_t count = large_counts[c];
                size_t bytes = count * sizeof(uint64_t);
                uint64_t *offsets = malloc(bytes), *sorted = malloc(bytes);
                if (!offsets || !sorted) {
                    fprintf(stderr, "out of memory\n");
                    return 2;
                }

                large_patterns[p].fill(offsets, count, types[t].top);
                memcpy(sorted, offsets, bytes);
                qsort(sorted, count, sizeof(uint64_t), compare_u64);

                checks++;
                if (!types[t].check(offsets, sorted, count)) {
                    failures++;
                    printf("FAIL: %s, %s, count %zu\n", types[t].name, large_patterns[p].name, count);
                }

                free(offsets);
                free(sorted);
            }
        }
    }

    // Randomly shaped inputs
    enum { RANDOM_CASES = 500, RANDOM_CAPACITY = 3000 };
    for (size_t t = 0; t < sizeof(types) / sizeof(types[0]); t++) {
        for (int round = 0; round < RANDOM_CASES; round++) {
            uint64_t offsets[RANDOM_CAPACITY], sorted[RANDOM_CAPACITY];
            uint64_t seed = rng_state;
            size_t count = fill_random_shape(offsets, RANDOM_CAPACITY, types[t].top);
            memcpy(sorted, offsets, count * sizeof(uint64_t));
            qsort(sorted, count, sizeof(uint64_t), compare_u64);

            checks++;
            if (!types[t].check(offsets, sorted, count)) {
                failures++;
                printf("FAIL: %s, random shape, count %zu, generator state %llu\n",
                       types[t].name, count, (unsigned long long)seed);
            }
        }
    }

    // Allocation failures on a large array whose buckets come out crowded, so
    // that the sort leaves the bucket route for the radix sort part-way
    {
        enum { CROWDED_COUNT = 200000 };
        uint64_t *offsets = malloc(CROWDED_COUNT * sizeof(uint64_t));
        uint64_t *sorted = malloc(CROWDED_COUNT * sizeof(uint64_t));
        if (!offsets || !sorted) {
            fprintf(stderr, "out of memory\n");
            return 2;
        }
        // 1024 widely separated keys give >512 heavy buckets. A repeat at
        // sampled positions forces a sparse attempt before bucket counting.
        for (size_t i = 0; i < CROWDED_COUNT; i++) offsets[i] = (next_u64() % 1024) * 1000003;
        offsets[CROWDED_COUNT / 64] = offsets[0];
        memcpy(sorted, offsets, CROWDED_COUNT * sizeof(uint64_t));
        qsort(sorted, CROWDED_COUNT, sizeof(uint64_t), compare_u64);
        for (size_t t = 0; t < sizeof(types) / sizeof(types[0]); t++) {
            for (long first = -1; first <= 2; first++) {
                allocation_index = 0;
                fail_first = fail_last = first;
                int ok = types[t].check(offsets, sorted, CROWDED_COUNT);
                // Allocations are sparse, bucket and finally radix scratch.
                ok = ok && trace.failed == (first >= 0) && trace.crowded == (first != 1)
                     && trace.fallback == (first == 1 || first == 2)
                     && trace.radix == (first < 1) && trace.peak > 0 && !trace.depth;
                fail_first = fail_last = -1;

                checks++;
                if (!ok) {
                    failures++;
                    printf("FAIL: %s, allocation %ld failing, crowded buckets\n", types[t].name, first);
                }
            }
        }
        free(offsets);
        free(sorted);
    }

    // Allocation failures: the array must still end up sorted
    enum { ALLOCATION_COUNT = 5000 };
    for (size_t t = 0; t < sizeof(types) / sizeof(types[0]); t++) {
        for (size_t p = 0; p < sizeof(allocation_patterns) / sizeof(allocation_patterns[0]); p++) {
            static uint64_t offsets[ALLOCATION_COUNT], sorted[ALLOCATION_COUNT];
            allocation_patterns[p](offsets, ALLOCATION_COUNT, types[t].top);
            memcpy(sorted, offsets, sizeof(offsets));
            qsort(sorted, ALLOCATION_COUNT, sizeof(uint64_t), compare_u64);

            for (long first = 0; first < 6; first++) {
                for (int every_later_one = 0; every_later_one < 2; every_later_one++) {
                    allocation_index = 0;
                    fail_first = first;
                    fail_last = every_later_one ? LONG_MAX : first;
                    int ok = types[t].check(offsets, sorted, ALLOCATION_COUNT);
                    if (allocation_patterns[p] == pat_band_in_middle && first == 0)
                        ok = ok && trace.failed && !trace.bulk;
                    if (allocation_patterns[p] == pat_band_in_middle && first == 1)
                        ok = ok && trace.bulk && trace.max_depth > 1;
                    fail_first = fail_last = -1;

                    checks++;
                    if (!ok) {
                        failures++;
                        printf("FAIL: %s, allocation %ld%s failing, pattern %zu\n", types[t].name,
                               first, every_later_one ? " onwards" : "", p);
                    }
                }
            }
        }
    }

    checks++;
    if (injected_failures == 0) {
        failures++;
        printf("FAIL: no allocation failure was ever injected\n");
    }

    checks++;
    if (!check_legacy_entry_point()) {
        failures++;
        printf("FAIL: AHB_Sort legacy entry point\n");
    }

    printf("%d/%d checks passed\n", checks - failures, checks);
    return failures ? 1 : 0;
}
