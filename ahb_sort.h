/*
 * Adaptive Hybrid Bucket Sort (AHB Sort)
 * =====================================
 * An optimized bucket sort for integer arrays. Single header, C99.
 *
 *     #include "ahb_sort.h"
 *
 *     void ahb_sort_i32(int32_t  *arr, size_t count);
 *     void ahb_sort_u32(uint32_t *arr, size_t count);
 *     void ahb_sort_i64(int64_t  *arr, size_t count);
 *     void ahb_sort_u64(uint64_t *arr, size_t count);
 *
 * Each sorts the array in ascending order, for any values of that type.
 * The sort needs O(count) temporary memory; if that cannot be allocated it
 * falls back to the C library's qsort, so the array always ends up sorted.
 * Arrays of more than UINT32_MAX elements are also handed to qsort.
 *
 * AHB_Sort(int *arr, int size) is kept for existing code.
 *
 * Every function is static, and everything this header defines is prefixed
 * with ahb_ or AHB_.
 *
 * How this file is organised: the algorithm is written once, as a template
 * in the second half of the file. The first half includes the file itself
 * once per element type to generate the four functions, so the file must
 * keep the name ahb_sort.h.
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef AHB_SORT_TEMPLATE_PASS

#ifndef AHB_SORT_H
#define AHB_SORT_H

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* Optional callback macro, defined by the caller before inclusion.
 * AHB_TRACE(event_name_string, value, detail) must evaluate its arguments
 * at most once. No global state or trace code in ordinary builds. */
#ifdef AHB_TRACE
#define AHB_EVENT(name, value, detail) AHB_TRACE(#name, (size_t)(value), (size_t)(detail))
#else
#define AHB_EVENT(name, value, detail) ((void)0)
#endif

/* Workspace always contains at least one element. Zero signals overflow. */
static inline size_t ahb_workspace_size(size_t count, size_t element_bytes,
                                        size_t slots, size_t slot_bytes) {
    if (count > SIZE_MAX / element_bytes) return 0;
    size_t data_bytes = count * element_bytes;
    if (slots > (SIZE_MAX - data_bytes) / slot_bytes) return 0;
    return data_bytes + slots * slot_bytes;
}

static inline char *ahb_allocate(size_t bytes) {
    char *p = bytes ? (char *)malloc(bytes) : NULL;
    if (p) {
        AHB_EVENT(allocate, bytes, 0);
    } else {
        AHB_EVENT(allocation_failed, bytes, 0);
    }
    return p;
}

/* A parent keeps one counter table for use by successive children.
 * Never share an active table with a descendant. */
typedef struct {
    uint32_t *data;
    size_t slots;
} ahb_counters;

static inline void ahb_release_counters(ahb_counters *cache) {
    if (cache->data) {
        AHB_EVENT(release, cache->slots * sizeof(uint32_t), 0);
        free(cache->data);
        cache->data = NULL;
        cache->slots = 0;
    }
}

static inline uint32_t *ahb_borrow(ahb_counters *cache, size_t slots) {
    if (cache->slots < slots) {
        ahb_release_counters(cache);
        size_t bytes = slots <= SIZE_MAX / sizeof(uint32_t) ? slots * sizeof(uint32_t) : 0;
        cache->data = (uint32_t *)ahb_allocate(bytes);
        if (cache->data) cache->slots = slots;
    } else {
        AHB_EVENT(reuse, slots, cache->slots);
    }
    return cache->data;
}

/* Override before inclusion to compare the two wide-key schedules. */
#ifndef AHB_SMALL_DIGITS
#if defined(__x86_64__) || defined(_M_X64)
#define AHB_SMALL_DIGITS 1
#else
#define AHB_SMALL_DIGITS 0
#endif
#endif

#define AHB_SORT_TEMPLATE_PASS
#define AHB_CONCAT_(a, b) a##b
#define AHB_CONCAT(a, b) AHB_CONCAT_(a, b)

#define AHB_SUFFIX i32
#define AHB_T int32_t
#define AHB_U uint32_t
#include "ahb_sort.h"

#define AHB_SUFFIX u32
#define AHB_T uint32_t
#define AHB_U uint32_t
#include "ahb_sort.h"

#define AHB_SUFFIX i64
#define AHB_T int64_t
#define AHB_U uint64_t
#include "ahb_sort.h"

#define AHB_SUFFIX u64
#define AHB_T uint64_t
#define AHB_U uint64_t
#include "ahb_sort.h"

#undef AHB_CONCAT
#undef AHB_CONCAT_
#undef AHB_SORT_TEMPLATE_PASS
#undef AHB_EVENT

/* AHB_Sort treats an int array as int32_t, so int must be 32 bits wide. */
typedef char ahb_sort_requires_32_bit_int[sizeof(int) == sizeof(int32_t) ? 1 : -1];

/* The original entry point, kept for existing code. */
static inline void AHB_Sort(int *arr, int size) {
    if (size > 1) ahb_sort_i32((int32_t *)arr, (size_t)size);
}

#endif /* AHB_SORT_H */

#else /* AHB_SORT_TEMPLATE_PASS */

/*
 * Template: generates ahb_sort_<suffix> and its helpers for one element type.
 *
 *   AHB_SUFFIX  name suffix, e.g. i32
 *   AHB_T       element type
 *   AHB_U       unsigned type of the same width as AHB_T
 */

#define AHB_SORT_FN AHB_CONCAT(ahb_sort_, AHB_SUFFIX)
#define AHB_COUNT_FN AHB_CONCAT(ahb_count_range_, AHB_SUFFIX)
#define AHB_INSERTION_FN AHB_CONCAT(ahb_insertion_sort_, AHB_SUFFIX)
#define AHB_DISTANCE_FN AHB_CONCAT(ahb_distance_, AHB_SUFFIX)
#define AHB_RUNS_FN AHB_CONCAT(ahb_sort_runs_, AHB_SUFFIX)
#define AHB_COMPARE_FN AHB_CONCAT(ahb_compare_, AHB_SUFFIX)
#define AHB_FIND_FN AHB_CONCAT(ahb_sparse_find_, AHB_SUFFIX)
#define AHB_SLOT_FN AHB_CONCAT(ahb_sparse_slot_, AHB_SUFFIX)
#define AHB_SPILL_FN AHB_CONCAT(ahb_sparse_spill_, AHB_SUFFIX)
#define AHB_SPARSE_FN AHB_CONCAT(ahb_sparse_sort_, AHB_SUFFIX)
#define AHB_DIGITS_FN AHB_CONCAT(ahb_sort_digits_, AHB_SUFFIX)
#define AHB_RADIX_FN AHB_CONCAT(ahb_radix_sort_, AHB_SUFFIX)
#define AHB_BULK_FN AHB_CONCAT(ahb_bulk_sort_, AHB_SUFFIX)

/* Radix sort: at most seven passes of at most 11 bits. Evenly spread data
 * goes that way only from 65536 elements; below that, one bucket per element
 * and a final insertion pass are faster. */
#define AHB_RADIX_DIGIT 11
#define AHB_RADIX_SHORT_BITS (3 * AHB_RADIX_DIGIT)
#define AHB_RADIX_LONG_MIN ((size_t)1048576)
#define AHB_RADIX_SPREAD_MIN ((size_t)65536)
#define AHB_LOCAL_ORDER 144
#define AHB_BULK_MIN ((size_t)4096)
#define AHB_LOOK_MIN ((size_t)16384)
#define AHB_FEW_BUCKETS 512
#define AHB_CROWDED 32

/* Slot of a value in the 4096-slot table of the sparse sort */
#define AHB_HASH(x) ((size_t)(((uint64_t)(AHB_U)(x) * 0x9E3779B97F4A7C15ULL) >> 52))

/* Bucket of an element: its offset from the minimum, divided by the bucket
 * width (a power of two). Unsigned subtraction gives the exact offset for any
 * pair of values, including ones whose difference overflows the signed type. */
#define AHB_BUCKET_OF(x) ((size_t)(((AHB_U)(x) - min_u) >> shift))

/* Subtract unsigned values so even the distance between the two
 * extremes of a signed type fits. */
static inline AHB_U AHB_DISTANCE_FN(AHB_T a, AHB_T b) {
    return a > b ? (AHB_U)a - (AHB_U)b : (AHB_U)b - (AHB_U)a;
}

/* Helper for small arrays */
static inline void AHB_INSERTION_FN(AHB_T *arr, size_t count) {
    for (size_t i = 1; i < count; i++) {
        AHB_T key = arr[i];
        size_t j = i;
        while (j > 0 && arr[j - 1] > key) {
            arr[j] = arr[j - 1];
            j--;
        }
        arr[j] = key;
    }
}

/* Compare scalar keys or the first member of a run record. */
static int AHB_COMPARE_FN(const void *a, const void *b) {
    AHB_T x = *(const AHB_T *)a, y = *(const AHB_T *)b;
    return (x > y) - (x < y);
}

/* A wide range can contain many distinct keys but few runs. Keep at most
 * one record per 64 input keys. Until every run fits, arr stays intact
 * so the caller can still try a different sort on failure. */
static int AHB_RUNS_FN(AHB_T *arr, size_t count) {
    typedef struct { AHB_T key; uint32_t length; } run;
    enum { AHB_MIN_RUN = 64, AHB_PROBE_RUNS = 32 };
    const size_t limit = count / AHB_MIN_RUN;
    const size_t bytes = ahb_workspace_size(limit, sizeof(run), 0, 1);
    run *runs = (run *)ahb_allocate(bytes);
    if (!runs) return 0;
    size_t i = 0, used = 0;
    while (i < count && used < limit) {
        size_t start = i;
        AHB_T key = arr[i++];
        while (i < count && arr[i] == key) i++;
        runs[used].key = key;
        runs[used].length = (uint32_t)(i - start);
        used++;
        /* Stop early when regularly spaced samples hid short runs. */
        if (used == AHB_PROBE_RUNS && i < AHB_PROBE_RUNS * AHB_MIN_RUN) break;
    }
    if (i == count) {
        AHB_EVENT(runs, count, used);
        /* The first member is the key, so the scalar comparator applies. */
        qsort(runs, used, sizeof(run), AHB_COMPARE_FN);
        AHB_T *out = arr;
        for (size_t j = 0; j < used; j++) {
            AHB_T key = runs[j].key;
            for (uint32_t left = runs[j].length; left; left--) *out++ = key;
        }
    } else {
        AHB_EVENT(runs_rejected, count, i);
    }
    AHB_EVENT(release, bytes, 0);
    free(runs);
    return i == count;
}

static inline void AHB_SORT_FN(AHB_T *arr, size_t count);

/* At most one eighth of the table is occupied. A nonzero count marks
 * an occupied slot, so a lookup never reads an uninitialized key. */
#define AHB_SLOTS 4096
static inline size_t AHB_SLOT_FN(AHB_T value, const AHB_T *keys, const uint32_t *counts) {
    size_t slot = AHB_HASH(value);
    while (counts[slot] && keys[slot] != value) slot = (slot + 1) & (AHB_SLOTS - 1);
    return slot;
}

/* Return the slot of an existing or newly inserted key. AHB_SLOTS
 * signals that this key would exceed the distinct key limit. */
static inline size_t AHB_FIND_FN(AHB_T value, AHB_T *keys, const uint32_t *counts,
                                 AHB_T *distinct, size_t *used, size_t capacity) {
    size_t slot = AHB_SLOT_FN(value, keys, counts);
    if (!counts[slot]) {
        if (*used == capacity) return AHB_SLOTS;
        keys[slot] = value;
        distinct[(*used)++] = value;
    }
    return slot;
}

/* Once the table is full, keep counting hits and gather exceptions in a
 * bounded buffer. Return the number of exceptions, or zero on failure.
 * The first element is a known miss. Never modify arr until success. */
static size_t AHB_SPILL_FN(AHB_T *arr, size_t count, size_t start,
                           const AHB_T *keys, uint32_t *counts) {
    /* Skip the extra scan if the range of keys is still growing. */
    const size_t step = (count - start) / 64;
    unsigned unseen = 0;
    for (size_t j = 0; j < 64; j++) {
        size_t slot = AHB_SLOT_FN(arr[start + j * step + step / 2], keys, counts);
        if (!counts[slot] && ++unseen > 8) return 0;
    }

    const size_t limit = count / 16;
    const size_t bytes = ahb_workspace_size(limit, sizeof(AHB_T), 0, 1);
    AHB_T *spill = (AHB_T *)ahb_allocate(bytes);
    if (!spill) return 0;

    size_t misses = 0;
    for (size_t j = start; j < count; j++) {
        AHB_T value = arr[j];
        size_t slot = AHB_SLOT_FN(value, keys, counts);
        if (counts[slot]) {
            counts[slot]++;
        } else if (misses < limit) {
            spill[misses++] = value;
        } else {
            AHB_EVENT(spill_rejected, count, misses + 1);
            misses = 0;
            break;
        }
    }
    if (misses) {
        memcpy(arr + count - misses, spill, misses * sizeof(AHB_T));
        AHB_EVENT(sparse_spill, count, misses);
    }
    AHB_EVENT(release, bytes, 0);
    free(spill);
    return misses;
}

/* Sort a small set of distinct keys and expand their counts. On overflow
 * keep a long counted prefix, or try separating occasional unknown keys.
 * On failure leave arr untouched and report where the table filled. */
static int AHB_SPARSE_FN(AHB_T *arr, size_t count, size_t *scanned, int group_runs) {
    /* Insertion sorting 512 distinct keys costs too much on small arrays. */
    const size_t capacity = count < 8192 ? 256 : count < 16384 ? count / 32 : 512;
    size_t keys_bytes = AHB_SLOTS * sizeof(AHB_T);
    size_t distinct_bytes = capacity * sizeof(AHB_T);
    const size_t bytes = keys_bytes + distinct_bytes + AHB_SLOTS * sizeof(uint32_t);
    char *memory = ahb_allocate(bytes);
    *scanned = 0;
    if (!memory) return 0;

    AHB_T *keys = (AHB_T *)memory;
    AHB_T *distinct = (AHB_T *)(memory + keys_bytes);
    uint32_t *counts = (uint32_t *)(memory + keys_bytes + distinct_bytes);
    size_t distinct_count = 0;
    memset(counts, 0, AHB_SLOTS * sizeof(uint32_t));

    /* Keep the ordinary hash loop free of per-key run checks. */
    size_t i;
    if (group_runs) {
        AHB_EVENT(sparse_runs, count, 0);
        for (i = 0; i < count;) {
            AHB_T value = arr[i];
            size_t slot = AHB_FIND_FN(value, keys, counts, distinct, &distinct_count, capacity);
            if (slot == AHB_SLOTS) break;
            size_t start = i++;
            while (i < count && arr[i] == value) i++;
            counts[slot] += (uint32_t)(i - start);
        }
    } else {
        for (i = 0; i < count; i++) {
            AHB_T value = arr[i];
            size_t slot = AHB_FIND_FN(value, keys, counts, distinct, &distinct_count, capacity);
            if (slot == AHB_SLOTS) break;
            counts[slot]++;
        }
    }

    *scanned = i;
    int sorted = i == count;
    if (!sorted && count >= 16384) {
        if (count - i <= count / 2) {
            sorted = 1;
        } else if (i >= 8 * capacity) {
            /* Only try a second scan after substantial repetition. */
            size_t misses = AHB_SPILL_FN(arr, count, i, keys, counts);
            if (misses) {
                i = count - misses;
                sorted = 1;
            }
        }
    }
    /* The recursive sort handles at most half the input. During the merge,
     * the gap from out to tail equals the number of counted keys left.
     * Any tail left after the last key is already in its final position. */
    if (sorted) {
        AHB_T *tail = arr + i;
        if (i != count) {
            AHB_EVENT(sparse_tail, count, count - i);
            AHB_SORT_FN(tail, count - i);
        } else {
            AHB_EVENT(sparse, count, distinct_count);
        }
        AHB_INSERTION_FN(distinct, distinct_count);
        AHB_T *out = arr;
        for (size_t d = 0; d < distinct_count; d++) {
            AHB_T value = distinct[d];
            size_t slot = AHB_SLOT_FN(value, keys, counts);
            while (tail != arr + count && *tail < value) *out++ = *tail++;
            for (uint32_t c = counts[slot]; c > 0; c--) *out++ = value;
        }
    }
    AHB_EVENT(release, bytes, 0);
    free(memory);
    return sorted;
}

/* Sort the low digits of the offsets, alternating two disjoint buffers.
 * The caller chooses which buffer must hold the result. Skipped constant
 * digits can change the parity, so decide whether to copy at the end.
 *
 * A counter that is read straight after it was written has to wait for that
 * write, so runs of elements with the same digit slow a plain radix sort to
 * less than half its speed. Two things keep such runs apart: the counting
 * pass alternates between two sets of counters for up to three digits,
 * and a pass whose neighbours
 * often share a digit is written from both ends of the array at once, the
 * front half filling each bucket upwards and the back half downwards. */
static void AHB_DIGITS_FN(AHB_T *arr, AHB_T *target, AHB_T *out, size_t count,
                          AHB_U min_u, unsigned passes, unsigned digit, uint32_t *counts) {
    AHB_T *source = arr;
    const size_t table = (size_t)1 << digit;
    const AHB_U mask = (AHB_U)(table - 1);
    const unsigned lanes = passes > 3 ? 1 : 2;
    uint32_t *lane = counts + passes * table;
    uint32_t *ends = counts + lanes * passes * table;
    memset(counts, 0, (lanes * passes + 1) * table * sizeof(*counts));
    size_t i;
    unsigned p;
    if (sizeof(AHB_U) > 4 && passes > 3) {
        /* Four to seven passes. A single histogram keeps the working set
         * small for these wide, scattered keys. Use a constant loop bound
         * in each case so compilers can unroll the digit extraction. */
#define AHB_COUNT_WIDE(n)                                            \
        for (i = 0; i < count; i++) {                                \
            AHB_U key = (AHB_U)arr[i] - min_u;                       \
            for (unsigned j = 0; j < (n); j++) {                     \
                counts[j * table + (key & mask)]++;                  \
                key >>= digit;                                       \
            }                                                        \
        }
        if (passes == 4) {
            AHB_COUNT_WIDE(4)
        } else if (passes == 5) {
            AHB_COUNT_WIDE(5)
        } else if (passes == 6) {
            AHB_COUNT_WIDE(6)
        } else {
            AHB_COUNT_WIDE(7)
        }
#undef AHB_COUNT_WIDE
    } else if (passes == 3) {
        uint32_t *c0 = counts, *c1 = counts + table, *c2 = counts + 2 * table;
        uint32_t *l0 = lane, *l1 = lane + table, *l2 = lane + 2 * table;
        for (i = 0; i + 1 < count; i += 2) {
            AHB_U key = (AHB_U)arr[i] - min_u, key2 = (AHB_U)arr[i + 1] - min_u;
            c0[key & mask]++;
            c1[(key >> digit) & mask]++;
            c2[(key >> (2 * digit)) & mask]++;
            l0[key2 & mask]++;
            l1[(key2 >> digit) & mask]++;
            l2[(key2 >> (2 * digit)) & mask]++;
        }
    } else if (passes == 2) {
        uint32_t *c0 = counts, *c1 = counts + table;
        uint32_t *l0 = lane, *l1 = lane + table;
        for (i = 0; i + 1 < count; i += 2) {
            AHB_U key = (AHB_U)arr[i] - min_u, key2 = (AHB_U)arr[i + 1] - min_u;
            c0[key & mask]++;
            c1[(key >> digit) & mask]++;
            l0[key2 & mask]++;
            l1[(key2 >> digit) & mask]++;
        }
    } else {
        for (i = 0; i + 1 < count; i += 2) {
            counts[((AHB_U)arr[i] - min_u) & mask]++;
            lane[((AHB_U)arr[i + 1] - min_u) & mask]++;
        }
    }
    if (i < count) {
        AHB_U key = (AHB_U)arr[i] - min_u;
        for (p = 0; p < passes; p++) counts[p * table + ((key >> (p * digit)) & mask)]++;
    }
    if (lanes == 2) {
        for (i = 0; i < passes * table; i++) counts[i] += lane[i];
    }

    for (p = 0; p < passes; p++) {
        uint32_t *c = counts + p * table;
        const unsigned shift = p * digit;
        if (c[(((AHB_U)source[0] - min_u) >> shift) & mask] == count) continue;
        uint32_t total = 0;
        for (size_t b = 0; b < table; b++) {
            uint32_t n = c[b];
            c[b] = total;
            total += n;
            ends[b] = total;
        }

        /* How often do neighbours share this digit? On arrays of 16384
         * elements or more, look at about 256 places. */
        const size_t stride = count / 256;
        size_t same = 0, near = 0, checked = 1;
        for (i = 0; count >= AHB_LOOK_MIN && i + 4 < count; i += stride) {
            const AHB_U d = (((AHB_U)source[i] - min_u) >> shift) & mask;
            const int next = ((((AHB_U)source[i + 1] - min_u) >> shift) & mask) == d;
            same += (size_t)next;
            near += (size_t)(next | (((((AHB_U)source[i + 2] - min_u) >> shift) & mask) == d) |
                             (((((AHB_U)source[i + 3] - min_u) >> shift) & mask) == d) |
                             (((((AHB_U)source[i + 4] - min_u) >> shift) & mask) == d));
            checked++;
        }

        if (near * 8 < checked) {
            for (i = 0; i < count; i++) {
                AHB_T value = source[i];
                target[c[(((AHB_U)value - min_u) >> shift) & mask]++] = value;
            }
        } else if (same * 8 >= checked * 7) {
            /* Long runs of one digit: move each run as a block */
            for (i = 0; i < count;) {
                const AHB_U d = (((AHB_U)source[i] - min_u) >> shift) & mask;
                size_t j = i + 1;
                while (j < count && ((((AHB_U)source[j] - min_u) >> shift) & mask) == d) j++;
                memcpy(target + c[d], source + i, (j - i) * sizeof(AHB_T));
                c[d] += (uint32_t)(j - i);
                i = j;
            }
        } else {
            size_t low = 0, high = count - 1;
            for (; low < high; low++, high--) {
                AHB_T front = source[low], back = source[high];
                target[c[(((AHB_U)front - min_u) >> shift) & mask]++] = front;
                target[--ends[(((AHB_U)back - min_u) >> shift) & mask]] = back;
            }
            if (low == high) {
                AHB_T value = source[low];
                target[c[(((AHB_U)value - min_u) >> shift) & mask]++] = value;
            }
        }
        AHB_T *swap = source;
        source = target;
        target = swap;
    }
    if (source != out) memcpy(out, source, count * sizeof(AHB_T));
}

/* On x86-64, large 11-bit scatters of wide keys lost to an extra pass with
 * smaller tables. For large wide arrays, partition on the high nine bits
 * first to keep subsequent passes local. Each bucket reuses the same
 * histogram and its original slice of arr. No allocation inside the loop. */
static int AHB_RADIX_FN(AHB_T *arr, size_t count, AHB_U min_u, unsigned bits) {
    unsigned passes = (bits + AHB_RADIX_DIGIT - 1) / AHB_RADIX_DIGIT;
    unsigned digit = (bits + passes - 1) / passes;
    unsigned high = 0;
    if (AHB_SMALL_DIGITS && sizeof(AHB_U) > 4 && bits > AHB_RADIX_SHORT_BITS &&
        count >= AHB_RADIX_LONG_MIN && digit == 11) {
        if (count >= ((size_t)1 << 22)) high = 9;
        digit = 10;
        passes = (bits - high + digit - 1) / digit;
    }
    const size_t partitions = high ? (size_t)1 << high : 0;
    const size_t lanes = passes > 3 ? 1 : 2;
    const size_t slots = partitions + ((lanes * passes + 1) << digit);
    const size_t bytes = ahb_workspace_size(count, sizeof(AHB_T), slots, sizeof(uint32_t));
    char *memory = ahb_allocate(bytes);
    if (!memory) return 0;
    AHB_EVENT(radix, count, passes + (high != 0));
    AHB_T *scratch = (AHB_T *)memory;
    uint32_t *counts = (uint32_t *)(memory + count * sizeof(AHB_T));
    if (high) {
        AHB_EVENT(partition, count, partitions);
        const unsigned shift = bits - high;
        uint32_t *ends = counts;
        counts += partitions;
        memset(ends, 0, partitions * sizeof(*ends));
        for (size_t i = 0; i < count; i++) ends[AHB_BUCKET_OF(arr[i])]++;
        uint32_t sum = 0;
        for (size_t b = 0; b < partitions; b++) {
            uint32_t n = ends[b];
            ends[b] = sum;
            sum += n;
        }
        for (size_t i = 0; i < count; i++) scratch[ends[AHB_BUCKET_OF(arr[i])]++] = arr[i];
        size_t start = 0;
        for (size_t b = 0; b < partitions; b++) {
            size_t stop = ends[b];
            if (stop > start) {
                AHB_DIGITS_FN(scratch + start, arr + start, arr + start, stop - start,
                              min_u, passes, digit, counts);
            }
            start = stop;
        }
    } else {
        AHB_DIGITS_FN(arr, scratch, arr, count, min_u, passes, digit, counts);
    }
    AHB_EVENT(release, bytes, 0);
    free(memory);
    return 1;
}

/* Sort for arrays whose bulk sits in a narrow band of values, with the rest
 * anywhere: [low, low + width] is the band, as offsets from min_u. One pass
 * counts the elements inside the band and copies the others aside; the
 * others are then sorted on their own and everything is written back in
 * order. The counting uses four sets of counters in turn, so that a value
 * that repeats does not make each update wait for the one before it.
 *
 * Returns 0, leaving the array untouched, if more than half the elements
 * turn out to lie outside the band or the memory cannot be allocated. */
static int AHB_BULK_FN(AHB_T *arr, size_t count, AHB_U min_u, AHB_U low, AHB_U width) {
    const size_t slots = (size_t)width + 2; /* one per value, and one spare for outsiders */
    const size_t bytes = ahb_workspace_size(count, sizeof(AHB_T), slots, 4 * sizeof(uint32_t));
    char *memory = ahb_allocate(bytes);
    if (!memory) return 0;
    AHB_T *outside = (AHB_T *)memory;
    uint32_t *c0 = (uint32_t *)(memory + count * sizeof(AHB_T)), *c1 = c0 + slots, *c2 = c1 + slots, *c3 = c2 + slots;
    memset(c0, 0, 4 * slots * sizeof(uint32_t));
    const AHB_U base = min_u + low;
    const size_t spare = (size_t)width + 1;
    size_t kept = 0, i = 0;

#define AHB_BULK_STEP(counters, value)                         \
    do {                                                       \
        const AHB_U offset = (AHB_U)(value) - base;            \
        const int inside = offset <= width;                    \
        counters[inside ? (size_t)offset : spare]++;           \
        outside[kept] = (value);                               \
        kept += (size_t)!inside;                               \
    } while (0)

    for (; i + 4 <= count; i += 4) {
        AHB_BULK_STEP(c0, arr[i]);
        AHB_BULK_STEP(c1, arr[i + 1]);
        AHB_BULK_STEP(c2, arr[i + 2]);
        AHB_BULK_STEP(c3, arr[i + 3]);
    }
    for (; i < count; i++) AHB_BULK_STEP(c0, arr[i]);
#undef AHB_BULK_STEP

    if (kept > count / 2) {
        AHB_EVENT(bulk_rejected, count, kept);
        AHB_EVENT(release, bytes, 0);
        free(memory);
        return 0;
    }

    /* Sort the outsiders; those below the band come first */
    AHB_EVENT(bulk, count, kept);
    AHB_SORT_FN(outside, kept);
    size_t below = 0;
    while (below < kept && (AHB_U)outside[below] - min_u < low) below++;

    AHB_T *out = arr;
    memcpy(out, outside, below * sizeof(AHB_T));
    out += below;
    for (size_t v = 0; v <= (size_t)width; v++) {
        AHB_T value = (AHB_T)(base + (AHB_U)v);
        for (uint32_t c = c0[v] + c1[v] + c2[v] + c3[v]; c > 0; c--) *out++ = value;
    }
    memcpy(out, outside + below, (kept - below) * sizeof(AHB_T));
    AHB_EVENT(release, bytes, 0);
    free(memory);
    return 1;
}

/* Count either the actual range or an enclosing bucket. The caller
 * supplies a verified range, so no additional bounds check is needed. */
static AHB_T *AHB_COUNT_FN(AHB_T *arr, size_t count, AHB_T *other, ahb_counters *cache,
                           AHB_U min_u, size_t range, unsigned low_bits, int group_runs) {
    uint32_t *counts;
    if (cache) {
        counts = ahb_borrow(cache, range);
        if (!counts) return NULL;
        memset(counts, 0, range * sizeof(uint32_t));
    } else {
        const size_t bytes = range <= SIZE_MAX / sizeof(uint32_t) ? range * sizeof(uint32_t) : 0;
        counts = bytes ? (uint32_t *)calloc(range, sizeof(uint32_t)) : NULL;
        if (!counts) {
            AHB_EVENT(allocation_failed, bytes, 0);
            return NULL;
        }
        AHB_EVENT(allocate, bytes, 0);
    }
    AHB_EVENT(counting, count, range);
    size_t i;
    if (low_bits) AHB_EVENT(compressed, count, low_bits);
    if (group_runs) {
        AHB_EVENT(count_runs, count, range);
        for (i = 0; i < count;) {
            size_t start = i;
            AHB_T key = arr[i++];
            while (i < count && arr[i] == key) i++;
            counts[((AHB_U)key - min_u) >> low_bits] += (uint32_t)(i - start);
        }
    } else if (low_bits) {
        for (i = 0; i < count; i++) counts[((AHB_U)arr[i] - min_u) >> low_bits]++;
    } else {
        for (i = 0; i < count; i++) counts[(AHB_U)arr[i] - min_u]++;
    }
    AHB_T *out = other ? other : arr;
    size_t v = 0;
    /* With many short or empty bins the loop trip count is unpredictable.
     * Store four keys while there is space, committing only the actual
     * count. Later bins overwrite any excess, including for empty bins.
     * The scalar loop handles the last zero to three positions. */
    if (range >= count / 4) {
        AHB_EVENT(write_four, count, range);
        size_t written = 0;
        for (; count - written >= 4; v++) {
            AHB_T value = (AHB_T)(min_u + ((AHB_U)v << low_bits));
            uint32_t c = counts[v];
            out[written] = out[written + 1] = out[written + 2] = out[written + 3] = value;
            for (uint32_t j = 4; j < c; j++) out[written + j] = value;
            written += c;
        }
        out += written;
    }
    for (; v < range; v++) {
        AHB_T value = (AHB_T)(min_u + ((AHB_U)v << low_bits));
        for (uint32_t c = counts[v]; c > 0; c--) *out++ = value;
    }
    if (cache) return other;
    AHB_EVENT(release, range * sizeof(uint32_t), 0);
    free(counts);
    return arr;
}

/* A child can borrow its parent's original array slice after distribution.
 * Return the buffer containing the result. A top-level call has only arr. */
#define AHB_IMPL_FN AHB_CONCAT(ahb_sort_impl_, AHB_SUFFIX)
static AHB_T *AHB_IMPL_FN(AHB_T *arr, size_t count, AHB_T *other, ahb_counters *cache);

static inline void AHB_SORT_FN(AHB_T *arr, size_t count) {
    AHB_EVENT(enter, count, sizeof(AHB_T));
    AHB_IMPL_FN(arr, count, NULL, NULL);
    AHB_EVENT(leave, count, sizeof(AHB_T));
}

static AHB_T *AHB_IMPL_FN(AHB_T *arr, size_t count, AHB_T *other, ahb_counters *cache) {
    if (count <= 1) return arr;
    if (count <= 16) {
        AHB_EVENT(insertion, count, 0);
        AHB_INSERTION_FN(arr, count);
        return arr;
    }

    /* Early exit for sorted sequences */
    size_t prefix = 1;
    while (prefix < count && arr[prefix] >= arr[prefix - 1]) prefix++;
    if (prefix == count) {
        AHB_EVENT(sorted, count, 0);
        return arr;
    }

    /* The first descent may follow a plateau. The nondecreasing prefix
     * is constant exactly when its endpoints match. */
    if (arr[prefix - 1] == arr[0]) {
        size_t k = prefix + 1;
        while (k < count && arr[k] <= arr[k - 1]) k++;
        if (k == count) {
            AHB_EVENT(reverse, count, 0);
            for (size_t a = 0, b = count - 1; a < b; a++, b--) {
                AHB_T swap = arr[a];
                arr[a] = arr[b];
                arr[b] = swap;
            }
            return arr;
        }
    }

    /* Bucket counters are 32-bit to keep the bookkeeping small */
    if (count > UINT32_MAX) {
        AHB_EVENT(fallback, count, 0);
        qsort(arr, count, sizeof(AHB_T), AHB_COMPARE_FN);
        return arr;
    }

    /* A long ascending run followed by a descending one. Include the
     * peak in the reversal and check that the two ranges do not overlap. */
    if (count >= 1024 && prefix >= count / 4) {
        if (arr[prefix - 2] <= arr[count - 1]) {
            size_t k = prefix + 1;
            while (k < count && arr[k] <= arr[k - 1]) k++;
            if (k == count) {
                AHB_EVENT(reverse_tail, count, prefix - 1);
                for (size_t a = prefix - 1, b = count - 1; a < b; a++, b--) {
                    AHB_T swap = arr[a];
                    arr[a] = arr[b];
                    arr[b] = swap;
                }
                return arr;
            }
        }

        /* Copy just a short unsorted tail. Merge from the back so the
         * prefix stays readable, even when every tail key precedes it. */
        const size_t tail = count - prefix;
        if (count < AHB_RADIX_SPREAD_MIN && tail <= count / 8) {
            const size_t bytes = ahb_workspace_size(tail, sizeof(AHB_T), 0, 1);
            AHB_T *copy = (AHB_T *)ahb_allocate(bytes);
            if (copy) {
                AHB_EVENT(merge_tail, count, tail);
                memcpy(copy, arr + prefix, bytes);
                AHB_SORT_FN(copy, tail);
                size_t left = prefix, right = tail;
                while (right && left) {
                    const size_t out = left + right - 1;
                    if (arr[left - 1] > copy[right - 1]) arr[out] = arr[--left];
                    else arr[out] = copy[--right];
                }
                if (right) memcpy(arr, copy, right * sizeof(AHB_T));
                AHB_EVENT(release, bytes, 0);
                free(copy);
                return arr;
            }
        }
    }

    /* Find the value range */
    AHB_T max_value = arr[0], min_value = arr[0];
    size_t i;
    for (i = 1; i < count; i++) {
        AHB_T val = arr[i];
        max_value = val > max_value ? val : max_value;
        min_value = val < min_value ? val : min_value;
    }

    /* span is (number of possible values in the range) - 1. Keeping it one
     * short of the range means it always fits in the unsigned type.
     * span >= 1 here: the array is unsorted, so it holds two distinct values. */
    const AHB_U min_u = (AHB_U)min_value;
    const AHB_U span = (AHB_U)max_value - min_u;

    /* Look at 64 evenly spaced elements to choose a strategy:
     *
     *   repeats  two samples are equal, so there may be few distinct values
     *   spread   the values look evenly spread over the range: no two samples
     *            are equal and every eighth of the range holds at least three
     *   ordered  the array is close to sorted, or made of sorted runs, so its
     *            elements reach the buckets more or less in sequence. One of:
     *            at least 48 of the 63 neighbouring samples are in ascending
     *            order (or 48 in descending order); at least 48 of the 64
     *            samples are in order with the element right after them; or
     *            the samples change direction at most 7 times (long rising
     *            and falling stretches). Random data gives about 32, 32
     *            and 41. */
    AHB_T sample[64];
    int spread = 0, repeats = 0, ordered = 0;
    unsigned equal = 0;
    if (count >= 1024) {
        unsigned bins[8] = {0};
        unsigned rising = 0, falling = 0, steps_up = 0, steps_down = 0, turns = 0;
        int direction = 0;
        const size_t step = count / 64;
        const AHB_U bin_width = span / 8 + 1;
        for (i = 0; i < 64; i++) {
            AHB_T value = arr[i * step], next = arr[i * step + 1];
            sample[i] = value;
            bins[((AHB_U)value - min_u) / bin_width]++;
            if (next >= value) steps_up++;
            if (next <= value) steps_down++;
        }
        for (i = 1; i < 64; i++) {
            const int d = (sample[i] > sample[i - 1]) - (sample[i] < sample[i - 1]);
            if (d >= 0) rising++;
            if (d <= 0) falling++;
            if (d && direction && d != direction) turns++;
            if (d) direction = d;
        }
        /* Each pair contributes once, plus once more for a tie. */
        equal = steps_up + steps_down - 64;
        ordered = rising >= 48 || falling >= 48 || steps_up >= 48 || steps_down >= 48 || turns <= 7;
        AHB_INSERTION_FN(sample, 64);
        for (i = 1; i < 64; i++) {
            if (sample[i] == sample[i - 1]) repeats = 1;
        }
        spread = !repeats;
        for (i = 0; i < 8; i++) {
            if (bins[i] < 3) spread = 0;
        }
    }

    /* A dense bulk with a wide rest: if 48 of the 64 samples fit in a band
     * narrower than an eighth of the element count, and than a sixteenth of
     * the whole range, count the band and sort only what falls outside it.
     * This comes before the plain counting path, which would otherwise
     * count over the whole range for the sake of a few stray values. The
     * band is stretched over any further samples that still fit, and
     * padded a little, since the sample's
     * extremes fall short of the band's real edges. */
    if (count >= AHB_BULK_MIN) {
        const AHB_U limit = (AHB_U)(count / 8);
        size_t first = 0;
        for (i = 1; i + 47 < 64; i++) {
            if ((AHB_U)sample[i + 47] - (AHB_U)sample[i] < (AHB_U)sample[first + 47] - (AHB_U)sample[first]) first = i;
        }
        size_t last = first + 47;
        if ((AHB_U)sample[last] - (AHB_U)sample[first] < limit && (AHB_U)sample[last] - (AHB_U)sample[first] <= span / 16) {
            while (first > 0 && (AHB_U)sample[last] - (AHB_U)sample[first - 1] < limit) first--;
            while (last < 63 && (AHB_U)sample[last + 1] - (AHB_U)sample[first] < limit) last++;
            AHB_U low = (AHB_U)sample[first] - min_u, high = (AHB_U)sample[last] - min_u;
            const AHB_U pad = (high - low) / 8 + 1;
            low = low > pad ? low - pad : 0;
            high = span - high > pad ? high + pad : span;
            if (AHB_BULK_FN(arr, count, min_u, low, high - low)) return arr;
        }
    }

    /* Sparse histograms become expensive to scan as they grow. Allow
     * up to twice as many slots as keys only for small uneven inputs. */
    const uint64_t count_limit = (spread || count >= AHB_RADIX_SPREAD_MIN ? 1 : 2) * (uint64_t)count;
    unsigned low_bits = 0;
    /* A fixed suffix (including a nonzero tag) vanishes in offsets from
     * the minimum. Only pay for a full verification if the sample suggests
     * enough shared bits to fit a compact histogram. span is nonzero, so
     * the shift is always strictly smaller than the element width. */
    if (count >= AHB_BULK_MIN && span >= count_limit && !(span & 1)) {
        AHB_U varying = span;
        for (i = 0; i < 64 && !(varying & 1); i++) varying |= (AHB_U)sample[i] ^ min_u;
        while (!((varying >> low_bits) & 1)) low_bits++;
        if ((span >> low_bits) < count) {
            for (i = 0; i < count; i++) varying |= (AHB_U)arr[i] ^ min_u;
            low_bits = 0;
            while (!((varying >> low_bits) & 1)) low_bits++;
        }
    }
    const AHB_U count_span = span >> low_bits;
    if (count_span < (low_bits ? count : count_limit)) {
        size_t range = (size_t)count_span + 1;
        AHB_T *result = AHB_COUNT_FN(arr, count, other, cache, min_u, range, low_bits, equal >= 48);
        if (result) return result;
        /* Allocation failed: carry on with the bucket pass below */
    }

    /* Group updates at 48 matching pairs. Require stronger evidence
     * before allocating records for a separate sort of whole runs. */
    if (equal >= 60 && AHB_RUNS_FN(arr, count)) return arr;

    /* Wide range but repeated values in the sample: try the sparse sort */
    size_t sparse_scanned = 0;
    if (repeats && AHB_SPARSE_FN(arr, count, &sparse_scanned, equal >= 48)) return arr;

    /* Wide data with enough distinct keys is radix sorted unless elements arrive in
     * order, which makes the bucket route below two to three times faster
     * than a radix sort. Being sorted in the large is not enough for that:
     * what counts is order between elements that are close together.
     *
     * local_order: in 64 windows of four consecutive elements, count how far
     * the number of inversions (0 to 6) is from the 3 that random data
     * averages. Random data scores about 75 in total, monotone stretches
     * 192; 144 or more counts as ordered. So does an array in which nearly
     * every element is smaller than the one eight places on (or nearly every
     * one larger), which is how data a few places out of position looks. */
    int keep_buckets = 0, local_order = 0, interleaved = 0, moving_runs = 0;
    if (count >= 1024) {
        const size_t step = count / 64;
        const AHB_U far_apart = span / 64;
        unsigned moving = 0, score = 0, even_up = 0, odd_up = 0, far = 0, late = 0, close_two = 0;
        for (i = 0; i < 64; i++) {
            const AHB_T *w = arr + i * step;
            int inversions = (w[0] > w[1]) + (w[0] > w[2]) + (w[0] > w[3]) + (w[1] > w[2]) + (w[1] > w[3]) + (w[2] > w[3]);
            score += (unsigned)(inversions > 3 ? inversions - 3 : 3 - inversions);
            late += w[8] < w[0];
            /* A fixed stride also covers ground quickly but preserves
             * regular bucket access. Only count varying steps here. */
            moving += AHB_DISTANCE_FN(w[0], w[8]) > span / 1024 &&
                      (AHB_U)w[1] - (AHB_U)w[0] != (AHB_U)w[2] - (AHB_U)w[1];
            far += AHB_DISTANCE_FN(w[0], w[1]) > far_apart;
            close_two += AHB_DISTANCE_FN(w[0], w[2]) <= far_apart;
            if ((i * step) & 1) {
                odd_up += w[0] < w[2];
                even_up += w[1] < w[3];
            } else {
                even_up += w[0] < w[2];
                odd_up += w[1] < w[3];
            }
        }
        local_order = score >= AHB_LOCAL_ORDER || late <= 3 || late >= 61;

        /* Locally sorted batches may still sweep across the entire
         * range many times. Check diversity before routing them to radix:
         * periodic waves often visit the very same values every cycle. */
        moving_runs = local_order && far < 16 && moving >= 48;

        /* Interleaved sequences: neighbours are far apart in value, yet the
         * array is ordered at a longer stride. Two sequences, each rising or
         * falling, show up at stride two. Require nearby values within a
         * stream: a wrapping counter can rise often at stride two while
         * jumping across a substantial fraction of the range each time. */
        if (far >= 32 && close_two >= 32 && (even_up >= 48 || even_up <= 16) &&
            (odd_up >= 48 || odd_up <= 16)) interleaved = 1;

        /* A few interleaved rising (or falling) sequences: samples that are
         * neighbours in value are then also in order of position. */
        if (far >= 32 && !interleaved && !repeats) {
            unsigned char order[64];
            unsigned forward = 0, backward = 0;
            for (i = 0; i < 64; i++) {
                AHB_T value = arr[i * step];
                size_t j = i;
                while (j > 0 && arr[order[j - 1] * step] > value) {
                    order[j] = order[j - 1];
                    j--;
                }
                order[j] = (unsigned char)i;
            }
            for (i = 1; i < 64; i++) {
                if (order[i] > order[i - 1]) forward++;
                else backward++;
            }
            if (forward >= 48 || backward >= 48) interleaved = 1;
        }

        /* An even sample stride can see only the ordered half of an
         * alternating input. Verify locality on the other half too. */
        if (!(step & 1) && far >= 32 && close_two >= 48 && (local_order || interleaved)) {
            unsigned other = 0;
            for (i = 0; i < 64; i++) {
                const AHB_T *w = arr + i * step;
                other += AHB_DISTANCE_FN(w[1], w[3]) <= far_apart;
            }
            if (other < 16) local_order = interleaved = 0;
        }
    }
    /* Further reasons to keep the buckets, read off the sorted sample */
    if (count >= 1024) {
        keep_buckets = local_order || interleaved;

        /* Data packed into a few clusters is better served by buckets */
        if (!keep_buckets) {
            const AHB_U cell = span / 8192 + 1;
            unsigned occupied = 1;
            for (i = 1; i < 64; i++) {
                if (((AHB_U)sample[i] - min_u) / cell != ((AHB_U)sample[i - 1] - min_u) / cell) occupied++;
            }
            /* At intermediate sizes the cost of scanning mostly empty
             * buckets outweighs the benefit of isolating tight clusters. */
            if ((count < AHB_RADIX_SPREAD_MIN && occupied < 32) ||
                (count >= AHB_RADIX_LONG_MIN && occupied < 8)) {
                AHB_EVENT(clustered, count, occupied);
                keep_buckets = 1;
            }
        }

        /* The middle half of the sample spans fewer values than an eighth
         * of the element count: the bulk of the data is dense, and buckets
         * followed by counting handle that better */
        if ((AHB_U)sample[47] - (AHB_U)sample[16] < (AHB_U)(count / 8)) {
            AHB_EVENT(dense_middle, count, 0);
            keep_buckets = 1;
        }

        /* A few thousand distinct values slip past 64 samples. On a large
         * array, look for repeats among 256 more. */
        if (!keep_buckets && !repeats && count >= AHB_RADIX_SPREAD_MIN) {
            AHB_T more[256];
            const size_t wide_step = count / 256;
            for (i = 0; i < 256; i++) {
                AHB_T value = arr[i * wide_step + wide_step / 2];
                size_t j = i;
                while (j > 0 && more[j - 1] > value) {
                    more[j] = more[j - 1];
                    j--;
                }
                more[j] = value;
            }
            for (i = 1; i < 256; i++) {
                if (more[i] == more[i - 1]) {
                    AHB_EVENT(extra_repeats, count, 0);
                    repeats = 1;
                    break;
                }
            }
        }
    }

    /* Wide 64-bit ranges need four to six passes. For smaller arrays
     * the bucket route is cheaper than five or six complete scatters. */
    unsigned bits = 1;
    while (bits < sizeof(AHB_U) * 8 && (span >> bits) != 0) bits++;
    const size_t radix_min = bits <= AHB_RADIX_SHORT_BITS ? (size_t)1024 :
                             bits <= 4 * AHB_RADIX_DIGIT ? AHB_RADIX_SPREAD_MIN : AHB_RADIX_LONG_MIN;
    const int radix_fits = count >= radix_min;
    /* A repeated key can hide a large random component. Probe 4096
     * evenly spaced keys in a 512-byte bitmap. Random keys fill about
     * 2590 bits, a half-random mix at least about 1600, and a palette
     * of 1024 keys cannot fill more than 1024. This is only a hint. */
    if (((repeats && !keep_buckets) || moving_runs) && radix_fits && count >= AHB_RADIX_SPREAD_MIN) {
        uint64_t seen[64] = {0};
        unsigned occupied = 0;
        const size_t step = count / 4096;
        for (i = 0; i < 4096; i++) {
            size_t slot = AHB_HASH(arr[i * step + step / 2]);
            uint64_t bit = (uint64_t)1 << (slot & 63);
            occupied += !(seen[slot >> 6] & bit);
            seen[slot >> 6] |= bit;
        }
        AHB_EVENT(diversity, count, occupied);
        keep_buckets = occupied < (moving_runs ? 2048u : 1536u);
    } else if (repeats) {
        keep_buckets = 1;
    }
    if (radix_fits && count >= (spread ? AHB_RADIX_SPREAD_MIN : (size_t)1024) && !keep_buckets) {
        if (AHB_RADIX_FN(arr, count, min_u, bits)) return arr;
    }

    if (!radix_fits) AHB_EVENT(radix_limit, count, bits);
    if (spread && count < AHB_RADIX_SPREAD_MIN) AHB_EVENT(small_spread, count, 0);
    if (local_order) AHB_EVENT(local_order, count, 0);
    if (interleaved) AHB_EVENT(interleaved, count, 0);
    if (repeats) AHB_EVENT(repeats, count, sparse_scanned);

    /* Choose how many buckets to aim for.
     *
     *   - count / 2 by default.
     *   - count for evenly spread data: that leaves so few elements per
     *     bucket that one insertion pass over the whole array finishes the
     *     job (see below).
     *   - Arrays of more than 2^21 elements get far fewer buckets, because
     *     the per-bucket counters stop fitting in the cache and every count
     *     and every move becomes a cache miss. The buckets are then large and
     *     are sorted recursively, each one small enough to stay in the cache.
     *     Evenly spread data gets count / 4096 buckets and other data 8192.
     *
     * Fewer buckets only help if the data really spreads over them, so the
     * limit is not applied when:
     *   - the array is close to sorted or made of sorted runs: it fills the
     *     buckets in sequence, which is already kind to the cache;
     *   - the sample falls into fewer than 32 of the 8192 buckets: the data
     *     sits in a few clusters, and narrow buckets isolate those at once. */
    size_t target = count / 2;
    int capped = 0;
    if (spread) {
        target = count;
        if (count > ((size_t)1 << 21) && !ordered) {
            if (interleaved && local_order) {
                /* Nearby keys from each stream still arrive together.
                 * Keep buckets small enough for a single insertion pass. */
                target = count / 4;
                AHB_EVENT(stream_buckets, count, target);
            } else {
                target = count / 4096;
                capped = 1;
            }
        }
    } else if (count > ((size_t)1 << 21) && !ordered) {
        const AHB_U wide_width = span / 8192 + 1;
        unsigned occupied = 1;
        for (i = 1; i < 64; i++) {
            if (((AHB_U)sample[i] - min_u) / wide_width != ((AHB_U)sample[i - 1] - min_u) / wide_width) {
                occupied++;
            }
        }
        if (occupied >= 32) {
            target = 8192;
            capped = 1;
        }
    }

    /* Round the bucket width up to a power of two so the bucket index is a
     * single shift.
     *
     * The width starts as ceil(range / target) with target >= 2, and rounding
     * it up to a power of two still leaves it <= span. So the minimum and
     * maximum always land in different buckets, and every recursive call
     * works on a strictly narrower range. */
    AHB_U bucket_width = span / (AHB_U)target + 1;
    unsigned shift = 0;
    while (((AHB_U)1 << shift) < bucket_width) shift++;
    size_t bucket_count = (size_t)(span >> shift) + 1;

    /* The outer sort owns one combined allocation. Siblings borrow the
     * other buffer and share counter storage, one table per active level. */
    const size_t data_bytes = count * sizeof(AHB_T);
    const size_t bookkeeping_bytes = bucket_count * sizeof(uint32_t);
    const size_t bytes = ahb_workspace_size(count, sizeof(AHB_T), bucket_count, sizeof(uint32_t));
    char *memory = cache ? NULL : ahb_allocate(bytes);
    AHB_T *buckets = cache ? other : (AHB_T *)memory;
    uint32_t *positions = cache ? ahb_borrow(cache, bucket_count) :
                          memory ? (uint32_t *)(memory + data_bytes) : NULL;
    if (!positions) {
        AHB_EVENT(fallback, count, 0);
        qsort(arr, count, sizeof(AHB_T), AHB_COMPARE_FN);
        return arr;
    }

    /* Each position starts as a count, becomes a write cursor, then
     * marks the end of the bucket. It stays live while children run. */
    memset(positions, 0, bookkeeping_bytes);

    /* How often do neighbouring elements share a bucket? A counter that is
     * read straight after it was written has to wait for that write, so runs
     * of elements in one bucket (sorted data, a value that repeats) make the
     * plain loops below several times slower. On arrays of 16384 elements or
     * more, look at about 256 places and pick the loop to suit:
     *
     *   rarely    one element at a time, in order;
     *   mostly    a whole run at a time;
     *   between   the four quarters of the array in step, so that a run
     *             costs one counter update in four. Not used when elements a
     *             quarter of the array apart often share a bucket: the
     *             quarters would then wait on each other all the same, and
     *             would mix up elements that arrive in sorted order. */
    const size_t quarter = count / 4;
    const size_t pair_stride = count / 256;
    size_t same_bucket = 0, near_bucket = 0, far_bucket = 0, pairs = 1;
    for (i = 0; count >= AHB_LOOK_MIN && i + 4 < count; i += pair_stride) {
        const size_t b = AHB_BUCKET_OF(arr[i]);
        const int next = AHB_BUCKET_OF(arr[i + 1]) == b;
        same_bucket += (size_t)next;
        near_bucket += (size_t)(next | (AHB_BUCKET_OF(arr[i + 2]) == b) | (AHB_BUCKET_OF(arr[i + 3]) == b) |
                                (AHB_BUCKET_OF(arr[i + 4]) == b));
        far_bucket += AHB_BUCKET_OF(arr[i + quarter < count ? i + quarter : i - quarter]) == b;
        pairs++;
    }
    const int by_runs = same_bucket * 8 >= pairs * 7;
    const int by_quarters = !by_runs && near_bucket * 8 >= pairs && far_bucket * 16 < pairs;
    const AHB_T *const q1 = arr + quarter, *const q2 = arr + 2 * quarter, *const q3 = arr + 3 * quarter;

    /* Count elements per bucket */
    if (by_runs) {
        for (i = 0; i < count;) {
            const size_t b = AHB_BUCKET_OF(arr[i]);
            size_t j = i + 1;
            while (j < count && AHB_BUCKET_OF(arr[j]) == b) j++;
            positions[b] += (uint32_t)(j - i);
            i = j;
        }
    } else if (by_quarters) {
        for (i = 0; i < quarter; i++) {
            positions[AHB_BUCKET_OF(arr[i])]++;
            positions[AHB_BUCKET_OF(q1[i])]++;
            positions[AHB_BUCKET_OF(q2[i])]++;
            positions[AHB_BUCKET_OF(q3[i])]++;
        }
        for (i = 4 * quarter; i < count; i++) positions[AHB_BUCKET_OF(arr[i])]++;
    } else {
        for (i = 0; i + 4 <= count; i += 4) {
            size_t b1 = AHB_BUCKET_OF(arr[i]);
            size_t b2 = AHB_BUCKET_OF(arr[i + 1]);
            size_t b3 = AHB_BUCKET_OF(arr[i + 2]);
            size_t b4 = AHB_BUCKET_OF(arr[i + 3]);

            positions[b1]++;
            positions[b2]++;
            positions[b3]++;
            positions[b4]++;
        }
        for (; i < count; i++) positions[AHB_BUCKET_OF(arr[i])]++;
    }

    /* Turn sizes into start offsets */
    uint32_t running_total = 0, largest_bucket = 0;
    size_t used_buckets = 0, heavy_buckets = 0;
    uint64_t squares = 0;
    const int may_leave = radix_fits && !local_order && !interleaved;
    if (may_leave) {
        for (i = 0; i < bucket_count; i++) {
            uint32_t bucket_size = positions[i];
            largest_bucket = bucket_size > largest_bucket ? bucket_size : largest_bucket;
            used_buckets += bucket_size != 0;
            heavy_buckets += bucket_size > 64;
            squares += (uint64_t)bucket_size * bucket_size;
            positions[i] = running_total;
            running_total += bucket_size;
        }
    } else {
        for (i = 0; i < bucket_count; i++) {
            uint32_t bucket_size = positions[i];
#ifdef AHB_TRACE
            used_buckets += bucket_size != 0;
#endif
            largest_bucket = bucket_size > largest_bucket ? bucket_size : largest_bucket;
            positions[i] = running_total;
            running_total += bucket_size;
        }
    }

    AHB_EVENT(occupancy, bucket_count, used_buckets);
    /* The sizes are now known exactly, which the sample could only guess at.
     * If they show that sorting the buckets will be slow, and the radix sort
     * can take this range, hand the array to it before moving anything. */
    if (may_leave) {
        int crowded;
        if (capped) {
            crowded = used_buckets > AHB_FEW_BUCKETS;
        } else {
            crowded = heavy_buckets > AHB_FEW_BUCKETS && squares > (uint64_t)AHB_CROWDED * count;
        }
        if (crowded) {
            AHB_EVENT(crowded, count, largest_bucket);
            if (memory) {
                AHB_EVENT(release, bytes, 0);
                free(memory);
            }
            if (!AHB_RADIX_FN(arr, count, min_u, bits)) {
                AHB_EVENT(fallback, count, 0);
                qsort(arr, count, sizeof(AHB_T), AHB_COMPARE_FN);
            }
            return arr;
        }
    }

    AHB_EVENT(buckets, count, largest_bucket);
    /* Distribute elements */
    if (by_runs) {
        for (i = 0; i < count;) {
            const size_t b = AHB_BUCKET_OF(arr[i]);
            size_t j = i + 1;
            while (j < count && AHB_BUCKET_OF(arr[j]) == b) j++;
            memcpy(buckets + positions[b], arr + i, (j - i) * sizeof(AHB_T));
            positions[b] += (uint32_t)(j - i);
            i = j;
        }
    } else if (by_quarters) {
        for (i = 0; i < quarter; i++) {
            AHB_T v0 = arr[i], v1 = q1[i], v2 = q2[i], v3 = q3[i];
            buckets[positions[AHB_BUCKET_OF(v0)]++] = v0;
            buckets[positions[AHB_BUCKET_OF(v1)]++] = v1;
            buckets[positions[AHB_BUCKET_OF(v2)]++] = v2;
            buckets[positions[AHB_BUCKET_OF(v3)]++] = v3;
        }
        for (i = 4 * quarter; i < count; i++) buckets[positions[AHB_BUCKET_OF(arr[i])]++] = arr[i];
    } else {
        for (i = 0; i < count; i++) buckets[positions[AHB_BUCKET_OF(arr[i])]++] = arr[i];
    }

    AHB_T *out = other ? other : arr;
    if (largest_bucket <= (spread ? 64u : 8u)) {
        /* Neighbouring buckets are already ordered. Finish all small
         * buckets together, writing directly to arr at the root and in
         * place for children. An exact limit of eight also makes this
         * cheap on inputs that did not look evenly spread in the sample. */
        AHB_EVENT(final_insertion, count, largest_bucket);
        out[0] = buckets[0];
        for (i = 1; i < count; i++) {
            AHB_T key = buckets[i];
            size_t j = i;
            while (j > 0 && out[j - 1] > key) {
                out[j] = out[j - 1];
                j--;
            }
            out[j] = key;
        }
    } else {
        /* Sort individual buckets */
        size_t threshold = count < 1024 ? count / 16 : 64;
        size_t bucket_start = 0;
        size_t pending = 0;
        ahb_counters children = {NULL, 0};
        for (i = 0; i < bucket_count; i++) {
            size_t bucket_end = positions[i];
            size_t bucket_size = bucket_end - bucket_start;
            AHB_T *bucket = &buckets[bucket_start];
            bucket_start = bucket_end;
            if (bucket_size <= 1) continue;

            /* A bucket filled from descending runs is the worst case for
             * insertion sort, and slow in the recursive call too: turn it
             * round first. Three elements in descending order are taken as
             * the sign; if the guess is wrong the bucket still gets sorted. */
            if (bucket_size >= 8 && bucket[0] > bucket[bucket_size / 2] &&
                bucket[bucket_size / 2] > bucket[bucket_size - 1]) {
                for (size_t a = 0, b = bucket_size - 1; a < b; a++, b--) {
                    AHB_T swap = bucket[a];
                    bucket[a] = bucket[b];
                    bucket[b] = swap;
                }
            }
            if (bucket_size > threshold) {
                const size_t start = bucket_end - bucket_size;
                AHB_EVENT(enter, bucket_size, sizeof(AHB_T));
                AHB_T *result = NULL;
                const AHB_U width = (AHB_U)1 << shift;
                /* Every offset in bucket i shares its upper bits. If the
                 * remaining range fits a dense histogram, skip the child's
                 * min/max scan and classifier. Let runs of identical keys
                 * reach the ordinary sorted check. */
                if (width <= bucket_size && bucket_size >= 256 && bucket[0] != bucket[bucket_size - 1]) {
                    AHB_EVENT(known_range, bucket_size, width);
                    const AHB_U base = min_u + ((AHB_U)i << shift);
                    result = AHB_COUNT_FN(bucket, bucket_size, arr + start, &children, base, (size_t)width, 0, 0);
                }
                if (!result) result = AHB_IMPL_FN(bucket, bucket_size, arr + start, &children);
                AHB_EVENT(leave, bucket_size, sizeof(AHB_T));
                if (result != bucket) {
                    if (out == buckets) {
                        memcpy(bucket, result, bucket_size * sizeof(AHB_T));
                    } else {
                        /* This child already wrote its final slice. Only
                         * copy preceding buckets that stayed in scratch. */
                        if (start > pending)
                            memcpy(out + pending, buckets + pending, (start - pending) * sizeof(AHB_T));
                        pending = bucket_end;
                    }
                }
            } else {
                AHB_INSERTION_FN(bucket, bucket_size);
            }
        }
        ahb_release_counters(&children);
        if (out != buckets && pending < count)
            memcpy(out + pending, buckets + pending, (count - pending) * sizeof(AHB_T));
    }

    if (memory) {
        AHB_EVENT(release, bytes, 0);
        free(memory);
    }
    return out;
}

#undef AHB_BUCKET_OF
#undef AHB_HASH
#undef AHB_RADIX_DIGIT
#undef AHB_RADIX_SHORT_BITS
#undef AHB_RADIX_LONG_MIN
#undef AHB_RADIX_SPREAD_MIN
#undef AHB_LOCAL_ORDER
#undef AHB_BULK_MIN
#undef AHB_LOOK_MIN
#undef AHB_FEW_BUCKETS
#undef AHB_CROWDED
#undef AHB_SLOTS
#undef AHB_FIND_FN
#undef AHB_SLOT_FN
#undef AHB_SPILL_FN
#undef AHB_SPARSE_FN
#undef AHB_DIGITS_FN
#undef AHB_RADIX_FN
#undef AHB_BULK_FN
#undef AHB_DISTANCE_FN
#undef AHB_RUNS_FN
#undef AHB_COMPARE_FN
#undef AHB_INSERTION_FN
#undef AHB_COUNT_FN
#undef AHB_IMPL_FN
#undef AHB_SORT_FN
#undef AHB_SUFFIX
#undef AHB_T
#undef AHB_U

#endif /* AHB_SORT_TEMPLATE_PASS */
