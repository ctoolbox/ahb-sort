# AHB Sort: An Optimized Bucket Sort Implementation 🚀

A pet project focused on optimizing the classic bucket sort algorithm through various techniques and improvements. The result is AHB (Adaptive Hybrid Bucket) Sort, a sort for integer arrays that is much faster than the C library's `qsort`, several times faster than the bucket sort it started from, and level with or ahead of a tuned radix sort. It keeps the bucket sort for data with some order or repetition in it and hands wide, unstructured data to a radix sort of its own.

## Performance Highlights 📊

Geometric mean over 6 input patterns and 5 array sizes (1,000 to 5,000,000 elements):

- 20.0x faster than `qsort`
- 3.9x faster than the original bucket sort
- 2.6x faster than a byte-wise LSD radix sort

Measured on an Apple M3 Max with Apple clang 21, `-O3 -march=native`. Numbers will differ on other machines.

**Read these as best-case figures.** The sort's thresholds were tuned on these same six input shapes, and `qsort` and a byte-wise radix sort are easy targets. Against stronger baselines on 12 shapes that played no part in the tuning, AHB Sort at 5M elements is 5.4x faster than pdqsort and 1.9x faster than a three-pass radix sort on average, and loses to that radix sort on two of the twelve; see [Inputs Outside the Tuning Set](#inputs-outside-the-tuning-set-) and [Stronger Baselines](#stronger-baselines-).

## Detailed Results (5M Elements) 📊

Best of 7 runs, in milliseconds. Lower is better.

| Input | AHB Sort | Original bucket | `qsort` | Radix (base 256) |
|---|---|---|---|---|
| Random, range 1000 | 1.64 | 16.43 | 172.98 | 15.32 |
| Random, range 1e9 | 11.62 | 47.16 | 422.46 | 14.59 |
| Nearly sorted | 12.97 | 38.95 | 167.52 | 38.28 |
| 100 distinct values | 3.34 | 16.32 | 106.72 | 34.61 |
| Exponential | 10.58 | 93.44 | 395.75 | 16.59 |
| Cluster + 1% outliers | 19.62 | 43.43 | 174.94 | 33.97 |

How many times faster AHB Sort is:

| Input | vs original bucket | vs `qsort` | vs radix |
|---|---|---|---|
| Random, range 1000 | 10.0x | 105.2x | 9.3x |
| Random, range 1e9 | 4.1x | 36.4x | 1.3x |
| Nearly sorted | 3.0x | 12.9x | 3.0x |
| 100 distinct values | 4.9x | 32.0x | 10.4x |
| Exponential | 8.8x | 37.4x | 1.6x |
| Cluster + 1% outliers | 2.2x | 8.9x | 1.7x |

## Results by Array Size 📈

Geometric mean speedup of AHB Sort over the 6 input patterns:

| Elements | vs original bucket | vs `qsort` | vs radix |
|---|---|---|---|
| 1,000 | 2.2x | 6.9x | 1.7x |
| 10,000 | 3.0x | 16.8x | 2.2x |
| 100,000 | 5.3x | 30.2x | 3.2x |
| 1,000,000 | 5.4x | 32.2x | 3.5x |
| 5,000,000 | 4.8x | 28.4x | 3.1x |

## Wide Data 🎲

Wide value ranges are where a bucket sort struggles: the elements have to be spread over a very large number of buckets, the bookkeeping stops fitting in the CPU cache, and the small buckets are finished with an insertion sort whose branches the CPU cannot predict. Profiling 5M uniform values showed 19 of the 23 ms going into sorting the cache-sized buckets, and an in-cache radix pass doing the same work in about 7 ms.

So wide data with no sign of order or repetition is now sorted by an LSD radix sort on `value - minimum`, in at most three passes of at most 11 bits. Subtracting the minimum means only the bits the data actually uses are sorted. With 32-bit elements, in milliseconds:

| Input | Elements | Before | AHB Sort | Radix (base 256) | vs radix |
|---|---|---|---|---|---|
| Random, range 1e9 | 100,000 | 0.46 | 0.21 | 0.27 | 1.3x |
| Random, range 1e9 | 1,000,000 | 4.69 | 2.06 | 2.89 | 1.4x |
| Random, range 1e9 | 5,000,000 | 23.45 | 11.62 | 14.59 | 1.3x |
| Exponential | 100,000 | 0.67 | 0.21 | 0.24 | 1.1x |
| Exponential | 1,000,000 | 8.14 | 2.07 | 2.85 | 1.4x |
| Exponential | 5,000,000 | 21.18 | 10.58 | 16.59 | 1.6x |

"Before" is the last version without a radix route.

### Counters that wait on themselves

A radix or bucket pass keeps one counter per bucket and bumps it for every element. When neighbouring elements land in the same bucket, each bump has to wait for the one before it to be written, and the pass runs several times more slowly than on scattered data. That is why a bit-reversed counter took 32 ms at 5M elements where random data took 12, and why plain radix sorts are slow on sorted and clustered input. Both routes now look at about 256 places in the array before each pass and pick a loop to suit:

- neighbours rarely share a bucket: one element at a time;
- neighbours mostly share a bucket: a whole run at a time, moved as a block;
- in between: the radix route writes from both ends of the array at once, and the bucket route reads the four quarters of the array in step.

The bit-reversed counter now takes 12 ms at 5M, and inputs made of sorted runs are 2x to 5x faster than before.

The bucket route is kept wherever the elements arrive in order, because there it is two to three times faster than a radix sort. Choosing between the two is the delicate part; see [How It Works](#how-it-works-).

## Inputs Outside the Tuning Set 🧪

The thresholds in the sort were chosen by timing the six inputs above, so those numbers flatter it. Five further sets of shapes have been written as checks, and all of them are in `experiments/baselines.cpp`. The first four (56 shapes) each exposed slowdowns that were then fixed, which makes them tuning inputs as well. The fifth was timed once, after the code was final, and nothing was changed in response.

### Shapes never used for tuning

32-bit elements, 5M elements, AHB Sort time in milliseconds. "Previous" is the version before the changes described under [Counters that wait on themselves](#counters-that-wait-on-themselves); "radix-2048" is an LSD radix sort with 11-bit digits (three passes).

| Input | AHB Sort | vs previous version | vs pdqsort | vs radix-2048 |
|---|---|---|---|---|
| Plateaus of 500 equal elements at random values | 10.7 | 2.2x | 2.8x | 3.6x |
| Sorted with each pair of neighbours swapped | 7.6 | 1.2x | 4.8x | 3.8x |
| Triangle waves | 11.8 | 1.0x | 3.3x | 2.2x |
| Two far bands | 14.7 | 1.4x | 6.7x | 1.6x |
| Arcsine distribution | 12.4 | 1.0x | 7.9x | 1.07x |
| Up, then down from the top | 10.8 | 2.5x | 2.0x | 2.4x |
| Seven rising sequences, interleaved | 7.1 | 1.0x | 13.1x | 1.9x |
| Random, every 20th element from a sorted sequence | 12.2 | 1.0x | 8.0x | 1.07x |
| Geometric distribution | 1.6 | 1.0x | 23.0x | 13.8x |
| First half 128 distinct values, second half random | 23.9 | 0.96x | 2.7x | 0.81x |
| Hashed counter | 24.7 | 0.96x | 3.9x | 0.50x |
| Strided permutation | 17.1 | 0.91x | 5.3x | 1.7x |

- **Against the previous version** the geometric mean is 1.19x at 5M, 1.22x at 1M and 1.24x at 100,000 elements. The largest slowdown is 9% (strided permutation at 5M).
- **Against pdqsort** the geometric mean is 5.4x at 5M (5.1x at 1M, 4.5x at 100,000) and AHB Sort wins every shape at every size.
- **Against the three-pass radix sort** the geometric mean is 1.9x at 5M (1.8x at 1M, 1.65x at 100,000).
- **A hashed counter at 5M is twice as slow as the radix sort** (24.7 ms against 12.3). It was just as slow before these changes. At 1M and 100,000 elements it is within 15% of the radix sort.
- **An array that is half few-distinct and half random** is 0.7x to 0.8x of the radix sort at every size: the sample sees repeats and keeps the buckets.
- **Two far bands at 1M** is 0.68x of the radix sort, and **strided permutation at 1M** is 0.80x.

### Shapes used for tuning

The four earlier sets found, in turn: bucket limits that made clustered and part-sorted data up to 2.5x slower; organ-pipe data that was not recognised as ordered; ordered shapes that were sent to the radix sort; and, in the fourth set, a bit-reversed counter that the radix route made 2.6x slower and descending runs that were three times slower than a radix sort. Each was fixed, and the conditions in [How It Works](#how-it-works-) are the result.

Geometric mean against the previous version, per set:

| Set | Shapes | 5,000,000 | 1,000,000 | 100,000 |
|---|---|---|---|---|
| Main benchmark | 6 | 1.02x | 1.20x | 1.21x |
| Set 1 | 16 | 1.34x | 1.33x | 1.38x |
| Set 2 | 16 | 1.08x | 1.10x | 1.13x |
| Set 3 | 12 | 1.14x | 1.08x | 1.06x |
| Set 4 | 12 | 1.49x | 1.43x | 1.29x |

The largest gains are descending runs (5.5x at 5M), an already descending array (4.3x), shuffled sorted runs (2.8x), a bit-reversed counter (2.6x), and arrays that are part sorted and part random (2.0x to 2.4x).

Two shapes are slower than before at 5M: "5000 distinct values" (0.76x, and 0.79x at 1M) and "low 16 bits zero" (0.86x). The first is a deliberate trade: after counting, a few thousand distinct values cannot be told apart from an array that is half duplicates, and sending both to the radix sort costs 1.3x on the one and gains 1.8x on the other.

Shapes that are still behind the three-pass radix sort: "one third one value" at 1M and 100,000 (0.63x), "sawtooth" at 100,000 (0.56x), "random walk" at 1M (0.61x), and "Cauchy tails", "log-uniform", "two clusters" and "half duplicates" at 100,000 (0.67x to 0.85x). "90% one value" and "Zipf-like" are behind pdqsort (0.4x to 0.6x at 100,000 and 5M).

## Stronger Baselines 🥊

`qsort` is an easy target, so `make baselines` times AHB Sort against `std::sort`, [pdqsort](https://github.com/orlp/pdqsort), [ska_sort](https://github.com/skarupke/ska_sort) (in place, and its out-of-place `ska_sort_copy`) and two LSD radix sorts: the byte-wise one from the main benchmark and one with 11-bit digits, which needs three passes instead of four. The two third-party headers are downloaded on first use and are not part of this repository. `make compare REF=<revision>` adds an earlier version of the header to the same table.

Geometric mean of each sort's time divided by AHB Sort's, 32-bit elements (above 1 means AHB Sort is faster). "Tuning" is the six inputs of the main benchmark, "other" is set 3:

| Elements | Inputs | `std::sort` | pdqsort | ska_sort | ska_sort_copy | Radix-256 | Radix-2048 |
|---|---|---|---|---|---|---|---|
| 100,000 | tuning | 7.2x | 6.5x | 7.4x | 3.5x | 3.1x | 2.8x |
| 100,000 | other | 6.0x | 6.0x | 5.2x | 1.8x | 1.7x | 1.7x |
| 1,000,000 | tuning | 7.9x | 7.5x | 8.0x | 4.1x | 3.6x | 3.1x |
| 1,000,000 | other | 6.3x | 6.4x | 5.2x | 1.7x | 1.7x | 1.6x |
| 5,000,000 | tuning | 6.9x | 6.5x | 6.0x | 3.7x | 3.1x | 2.9x |
| 5,000,000 | other | 6.9x | 6.6x | 5.9x | 1.8x | 1.8x | 1.6x |

- **Comparison sorts:** across all 74 shapes of the six sets, pdqsort is ahead on two: "90% one value" (0.5x to 0.6x) and "Zipf-like" at 100,000 elements (0.4x). Both are dominated by one small value.
- **Out-of-place radix sorts:** on wide data with no structure AHB Sort is level with the three-pass radix sort (1.03x to 1.10x), since it is doing the same work. It is ahead wherever there is order or repetition.
- **Where it wins:** narrow ranges (4x to 8x against the three-pass radix sort), few distinct values (4x to 6x), and ordered or run-structured data (2x to 4x).
- Sets 1 to 4 have all been used to adjust the sort; the fifth set above is the independent one.
- The radix sorts here are handed a scratch buffer allocated in advance, while AHB Sort allocates its own, which favours them slightly. One run on a busy machine; treat gaps under about 10% as noise.

## 64-bit Elements 📏

The first three tables are for 32-bit elements (`int`). The same benchmark with `int64_t` elements, over 10 input patterns (the six above plus four that need more than 32 bits), gives a geometric mean of:

- 15.2x faster than `qsort`
- 2.7x faster than an eight-pass byte-wise radix sort

At 5M elements (best of 7 runs, in milliseconds):

| Input | AHB Sort | `qsort` | Radix (base 256) | vs `qsort` | vs radix |
|---|---|---|---|---|---|
| Random, range 1000 | 2.83 | 172.18 | 21.80 | 60.9x | 7.7x |
| Random, range 1e9 | 13.75 | 421.42 | 21.63 | 30.6x | 1.6x |
| Nearly sorted | 13.92 | 167.16 | 42.98 | 12.0x | 3.1x |
| 100 distinct values | 3.97 | 106.11 | 41.52 | 26.8x | 10.5x |
| Exponential | 13.03 | 396.03 | 21.19 | 30.4x | 1.6x |
| Cluster + 1% outliers | 21.67 | 175.36 | 39.76 | 8.1x | 1.8x |
| Random, range 1e18 | 26.90 | 422.52 | 30.23 | 15.7x | 1.1x |
| Random, full 64-bit | 25.77 | 422.82 | 29.79 | 16.4x | 1.2x |
| 100 distinct over 1e18 | 4.82 | 127.77 | 76.87 | 26.5x | 16.0x |
| Exponential, scale 1e15 | 28.63 | 423.99 | 29.61 | 14.8x | 1.0x |

The radix route only takes ranges of up to 33 bits, so it helps 64-bit elements whose values fit in that (the first six rows) and not the four inputs that really use 64 bits. Those still go through the buckets, and their recursive calls reach the radix route once the range has narrowed.

## Performance Summary 🎯

1. **Where it shines**
   - Narrow value ranges: AHB Sort switches to a counting sort, about 100x faster than `qsort` from 100,000 elements up
   - Few distinct values, however far apart: a small hash table counts them, about 10x faster than radix sort at 5,000,000 elements
   - Ordered data and data made of sorted runs, rising or falling: 2x to 4x faster than a three-pass radix sort
   - Against `std::sort` and pdqsort: 5x to 7x faster on average

2. **Where it is level or loses**
   - Wide data with no order or repetition (random, exponential, Gaussian): radix sorted, 1.3x to 1.6x faster than a byte-wise radix sort and level with a three-pass one
   - Data dominated by one small value (90% one value, Zipf-like): up to 2.5x slower than pdqsort
   - Mixed arrays where the sample sees repeats but most elements are unrelated (a third of the elements equal, half the array few-distinct): 0.6x to 0.8x of a three-pass radix sort below about 2M elements
   - Very regular data that looks random to the sample: a hashed counter at 5M elements is twice as slow as a radix sort

3. **Caveats**
   - `qsort` calls its comparator through a function pointer, so it is a slow baseline; an inlined comparison sort would be closer. The radix sort is a plain byte-wise one. [Stronger Baselines](#stronger-baselines-) has both.
   - The main benchmark uses the inputs the sort was tuned on; see [Inputs Outside the Tuning Set](#inputs-outside-the-tuning-set-).
   - The benchmark sorts `int` arrays whose values are all non-negative and at most 1e9, because the original bucket sort baseline cannot handle wider ranges. AHB Sort itself handles the full range of every supported type, and the tests cover it.
   - Every threshold was tuned on 32-bit data on one machine, an Apple M3 Max; the 64-bit variants use the same settings. The array size at which AHB Sort switches to fewer buckets (2^21 elements) reflects that machine's caches (128 KB L1, 16 MB L2) and is probably not the best choice elsewhere.
   - The strategy is chosen from a sample of 64 elements, so it can be wrong. The result is always correctly sorted; a wrong guess only costs speed. About 1 in 12 evenly spread inputs fails the evenly-spread test by chance. "Random, full 64-bit" at 1,000,000 elements looks like one such case in the benchmark (7.2 ms, against 5.0 ms for "Random, range 1e18").

## How It Works 🔍

AHB Sort is built on the foundation of bucket sort but incorporates several optimizations and adaptive strategies:

1. **Initial Checks**
   - Handles edge cases (empty or single-element arrays)
   - Detects already sorted sequences, and turns a descending one round
   - Uses insertion sort for small arrays (n ≤ 16)
   - Finds the minimum and maximum in one pass

2. **Sampling**
   - For arrays of 1,024 elements or more, looks at 64 evenly spaced elements
   - *Evenly spread*: no two samples are equal and every eighth of the value range holds at least three of them
   - *Repeats*: two samples are equal, so there may be few distinct values
   - *Nearly sorted*: at least 48 of the 63 neighbouring samples are already in order, or at least 48 of the 64 samples are in order with the element right after them (which catches arrays made of sorted runs), or the samples change direction at most 7 times (which catches long rising and falling stretches). Random data gives about 32, 32 and 41
   - *Locally ordered*: at the same 64 places, windows of four consecutive elements are mostly monotone, or nearly every element is smaller than the one eight places on (or nearly every one larger). This is what separates data that arrives in order from data that is only sorted in the large
   - *Interleaved*: neighbours are far apart in value, yet the array is ordered at a longer stride

3. **Counting Path for Narrow Ranges**
   - If the range is at most 2n (at most n for evenly spread data), counts each value and writes the values straight back
   - No scratch buffer or bucket pass needed

4. **Sparse Path for Few Distinct Values**
   - If the sample has repeats, counts the distinct values in a 4,096-slot hash table, sorts them, and writes each back as many times as it occurred
   - Gives up as soon as it has seen more than 256 distinct values

5. **Radix Path**
   - Taken when the sample shows no repeats, the range fits in 33 bits, the array has at least 1,024 elements (65,536 if evenly spread; below that the bucket path is faster), and none of these says the buckets will do better:
     - the data is locally ordered or interleaved, because elements that arrive in order make the bucket path two to three times faster than a radix sort
     - clusters: the sample falls into fewer than 32 of 8,192 equal slices of the range
     - dense data: the middle half of the sample spans fewer values than an eighth of the element count
     - a few thousand distinct values: on arrays of 65,536 or more, repeats among 256 further samples
   - Sorts on `value - minimum` in at most three passes of at most 11 bits, counting all digits in one pass and skipping a pass in which every element has the same digit
   - Counts into two alternating sets of counters, and picks each pass's loop from how often neighbours share a digit (see [Counters that wait on themselves](#counters-that-wait-on-themselves))

6. **Bucket Path**
   - Aims for n / 2 buckets, or n buckets for evenly spread data
   - Arrays of more than 2^21 elements get far fewer buckets, so the bookkeeping stays in the cache: n / 4096 for evenly spread data and 8,192 for other data
   - That limit is skipped where it would not help: for nearly sorted data, which fills the buckets in sequence anyway; when the sample falls into fewer than 32 of the 8,192 buckets, because narrow buckets isolate clusters at once; and when the sparse path got through more than half the array before giving up
   - Rounds the bucket width up to a power of two, so the bucket index is a single shift
   - Counts, computes offsets, then distributes into one scratch buffer, with the loop for each chosen from how often neighbours share a bucket
   - **Second thoughts after counting:** the bucket sizes are then known exactly. If the data is not locally ordered or interleaved, the range fits the radix path, and the sizes show that finishing will be slow, the array goes to the radix path before anything has been moved. "Slow" means more than 512 buckets hold over 64 elements and the sum of squared sizes exceeds 32n; or, where the bucket count was limited, more than 512 buckets are in use

7. **Finishing the Buckets**
   - Ordinary case: small buckets are finished with insertion sort, and large buckets are sorted recursively; each level works on a strictly narrower range
   - A bucket that looks descending (first element above the middle one, middle above the last) is turned round first
   - Evenly spread data where every bucket came out small (64 elements or fewer): one insertion sort over the whole array. The buckets are already in order relative to each other, so no element moves further than its own bucket, and the sort skips the visit to each of the many tiny buckets
   - If the sample was wrong and a large bucket turns up, the sort goes back to the ordinary case

## Optimizations in Detail ⚡

### 1. Early Exit Strategies
- Immediate return for single-element arrays
- Detection of pre-sorted sequences, ascending or descending
- Small array optimization with insertion sort

### 2. Range Handling
- Integer-only min/max pass
- Unsigned offsets from the minimum, so any spread of values is safe, up to the full range of the type
- Counting sort when the range is narrow
- Hash-table counting when the values are few but far apart

### 3. Memory Management
- Single contiguous allocation for the scratch buffer and bucket bookkeeping
- One 32-bit counter per bucket: it holds the bucket's size, then its write position, and ends up marking where the next bucket starts
- Falls back to an in-place sort if that allocation fails

### 4. Distribution Techniques
- Shift-based bucket indexing
- Counting and distribution loops chosen per pass from how often neighbours share a bucket
- Bucket count chosen from the array size, the sample, and what fits in the cache

### 5. Sorting Strategy
- Adaptive threshold between recursion and insertion sort
- Single final insertion pass when every bucket is small
- Guaranteed progress at every recursion level

### Tried and Not Adopted
These were measured in `experiments/` and did not help on the test machine:
- Software write combining (buffering each bucket's elements and copying them in blocks): 10-16% slower on wide uniform data at 3M to 5M elements
- One scratch buffer shared across the recursion: no measurable difference
- Trying an insertion sort with a limited number of moves before anything else: slower on every input tested, including nearly sorted ones
- A variance-based bucket count (the original design): slower than a fixed n / 2
- Bucket boundaries taken from the sample's distribution, so that skewed data fills the buckets evenly: 12-20% faster on skewed data, 15% slower on uniform data, and far behind the radix route on both
- Leaving the radix route when its digit counts come out almost exactly equal (the bit-reversed counter case): faster at 5M elements, slower at 1M
- Counting sort for nearly sorted data whose range is under 2n: 1.5x slower, because writing the values back branches on a count that is 0, 1 or 2 with no pattern
- Reading the four quarters of the array in step on every input: 20% slower on three interleaved sorted runs and 2x slower on small arrays whose quarters share buckets, so it is now chosen per pass
- Sending every array that is sorted in the large to the radix path: 2x slower when elements are only a few places out of position, where radix passes run badly

## Implementation Details 🛠️

- Single header, C99, no dependencies beyond the standard library
- Sorts 32-bit and 64-bit integers, signed and unsigned, in ascending order
- Uses O(n) extra memory; if it cannot be allocated, falls back to `qsort`
- Arrays of more than `UINT32_MAX` elements are handed to `qsort`
- Sorts plain integers only, not records with a key
- All functions are `static`, and every name is prefixed with `ahb_` or `AHB_`

## Usage
```c
#include "ahb_sort.h"

void ahb_sort_i32(int32_t  *arr, size_t count);
void ahb_sort_u32(uint32_t *arr, size_t count);
void ahb_sort_i64(int64_t  *arr, size_t count);
void ahb_sort_u64(uint64_t *arr, size_t count);
```

For example:

```c
int32_t values[] = {5, -3, 2147483647, 0, -2147483648};
ahb_sort_i32(values, 5);
```

The original `AHB_Sort(int *arr, int size)` still works and calls `ahb_sort_i32`.

## Building and Testing

```sh
make test       # correctness tests against qsort, with AddressSanitizer and UBSan
make benchmark  # the benchmark behind the numbers above
make fuzz       # randomized comparison against qsort, with the same sanitizers
make variants   # timing comparison of experimental variants (see experiments/)
make baselines  # comparison against std::sort, pdqsort, ska_sort and two radix sorts
make compare REF=origin/main ARGS="--set all"   # the same, with an earlier version alongside
```

## Future Improvements 🔮

The planned work, in order, is in [ROADMAP.md](ROADMAP.md): the known slow cases first, then keeping the check harnesses in the repository, then the remaining optimization ideas.

## Contributing

Feel free to experiment with the code and submit improvements. This is a learning project aimed at understanding sorting algorithm optimization techniques.

## License

MIT - see [LICENSE](LICENSE).

---

*Exploring the limits of sorting algorithm optimization*
