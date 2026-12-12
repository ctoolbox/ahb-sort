# AHB Sort: An Optimized Bucket Sort Implementation 🚀

A pet project focused on optimizing the classic bucket sort algorithm through various techniques and improvements. The result is AHB (Adaptive Hybrid Bucket) Sort, a sort for integer arrays that is much faster than the C library's `qsort`, several times faster than the bucket sort it started from, and level with or ahead of a tuned radix sort. It combines counting, sparse counting, bucket sorting and radix sorting. The choice depends on the value range, sample order and how much of the input repeats.

See [recursive bucket workspace](#recursive-bucket-workspace) for changes since `150616d` and [set 8](#set-8-and-radix-partitioning) for the preceding cycle. See the [earlier held-out comparison](#seventh-set-after-classification-and-compression) and the [native x86-64 results](#native-x86-64-results) for measurements against `3a1e209`. The earlier headline numbers and tables through set 6 describe the dense-bulk version or its predecessors.

## Performance Highlights 📊

Geometric mean over 6 input patterns and 5 array sizes (1,000 to 5,000,000 elements):

- 24.9x faster than `qsort`
- 4.8x faster than the original bucket sort
- 3.4x faster than a byte-wise LSD radix sort

Measured on an Apple M3 Max with Apple clang 21, `-O3 -march=native`. Numbers will differ on other machines.

**Read these as best-case figures.** The sort's thresholds were tuned on these same six input shapes, and `qsort` and a byte-wise radix sort are easy targets. One of the six inputs, "cluster + 1% outliers", is also the exact case the dense-bulk path was written for; it alone lifted the first figure from 20.0x to 24.9x. On the 12 inputs in set 6, the dense-bulk version at 5M elements was 4.9x faster than pdqsort and 2.7x faster than a three-pass radix sort on average, and lost to that radix sort on two of the twelve. See [Inputs Outside the Tuning Set](#inputs-outside-the-tuning-set-) and [Stronger Baselines](#stronger-baselines-).

## Detailed Results (5M Elements) 📊

Best of 7 runs, in milliseconds. Lower is better.

| Input | AHB Sort | Original bucket | `qsort` | Radix (base 256) |
|---|---|---|---|---|
| Random, range 1000 | 1.71 | 16.91 | 173.64 | 15.56 |
| Random, range 1e9 | 11.68 | 47.47 | 418.64 | 14.81 |
| Nearly sorted | 13.30 | 38.35 | 165.70 | 37.80 |
| 100 distinct values | 3.26 | 16.20 | 105.04 | 34.43 |
| Exponential | 10.62 | 93.75 | 392.31 | 17.34 |
| Cluster + 1% outliers | 2.25 | 42.81 | 173.12 | 34.09 |

How many times faster AHB Sort is:

| Input | vs original bucket | vs `qsort` | vs radix |
|---|---|---|---|
| Random, range 1000 | 9.9x | 101.8x | 9.1x |
| Random, range 1e9 | 4.1x | 35.8x | 1.3x |
| Nearly sorted | 2.9x | 12.5x | 2.8x |
| 100 distinct values | 5.0x | 32.2x | 10.6x |
| Exponential | 8.8x | 36.9x | 1.6x |
| Cluster + 1% outliers | 19.0x | 77.0x | 15.2x |

## Results by Array Size 📈

Geometric mean speedup of AHB Sort over the 6 input patterns:

| Elements | vs original bucket | vs `qsort` | vs radix |
|---|---|---|---|
| 1,000 | 2.2x | 7.1x | 1.8x |
| 10,000 | 4.0x | 22.6x | 3.0x |
| 100,000 | 6.4x | 37.4x | 4.3x |
| 1,000,000 | 6.8x | 40.0x | 4.5x |
| 5,000,000 | 6.8x | 40.1x | 4.5x |

## Wide Data 🎲

Wide value ranges are where a bucket sort struggles: the elements have to be spread over a very large number of buckets, the bookkeeping stops fitting in the CPU cache, and the small buckets are finished with an insertion sort whose branches the CPU cannot predict. Profiling 5M uniform values showed 19 of the 23 ms going into sorting the cache-sized buckets, and an in-cache radix pass doing the same work in about 7 ms.

In the original measurements below, wide unordered 32-bit data went to an LSD radix sort on `value - minimum` in up to three passes of at most 11 bits. Subtracting the minimum means only the bits the data actually uses are sorted. With 32-bit elements, in milliseconds:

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

## A Dense Bulk with a Wide Rest 🧱

Some data sits almost entirely in a narrow band of values, with a few strays far away: a cluster with outliers, one value that dominates, a Zipf-like distribution. A counting sort would be ideal for the band but the strays make the range too wide for it, and in the bucket route nearly every element lands in the same one or two buckets.

If 48 of the 64 samples fit in a band narrower than an eighth of the element count, the sort now makes one pass that counts the elements inside the band and copies the others aside, sorts the others on their own, and writes everything back in order. In milliseconds at 5M elements:

| Input | Before | AHB Sort | pdqsort | Radix-2048 |
|---|---|---|---|---|
| Cluster + 1% outliers | 19.6 | 2.3 | 32.5 | 30.3 |
| 90% one value | 23.2 | 3.9 | 14.5 | 34.7 |
| Zipf-like | 18.6 | 2.6 | 18.1 | 31.8 |
| Pareto tail | 3.5 | 2.4 | 35.7 | 29.3 |

"90% one value" and "Zipf-like" were the two shapes on which pdqsort beat AHB Sort; it is now 2x to 7x behind on both at 100,000 elements and above.

## Inputs Outside the Tuning Set 🧪

The thresholds in the sort were chosen by timing the six inputs above, so those numbers flatter it. Eleven further sets of shapes are in `experiments/baselines.cpp`. Sets 1–10 have since been used for tuning or regression checks. [Set 11](#repeated-keys-and-histogram-output) was reserved for the latest comparison. Set 7 was written before the classification and compression changes and first timed on ARM64 after the changes were complete. The same code was subsequently tested on x86-64.

### Changes on the earlier inputs

The table shows speedups over `3a1e209` on inputs used during development, measured with `make compare REF=3a1e209 ARGS="--set set1 --set set3 --set set4 --set set5 1000000 5000000"`. The hashed counter used to look like two ordered streams. Checking stride-two distances sends it to radix directly. A second check estimates how many different keys are present when samples contain repeats.

| Input | 1M speedup | 5M speedup | Current time at 5M |
|---|---:|---:|---:|
| Hashed counter | 1.24× | 2.34× | 11.60 ms |
| Low 16 bits clear | 3.81× | 3.88× | 2.51 ms |
| One third one value | 1.86× | 1.21× | 15.52 ms |
| Half few-distinct, half random | 1.63× | 1.36× | 16.63 ms |
| Half duplicates | 1.28× | 1.07× | 15.15 ms |
| Two rising streams | 1.00× | 1.01× | 6.29 ms |
| Four rising streams | 1.03× | 0.98× | 6.83 ms |
| Seven rising streams | 0.97× | 1.00× | 7.04 ms |

### Seventh set after classification and compression

Apple Silicon, Apple Clang 21, `-O3 -march=native`. Each ratio is the other implementation's time divided by AHB's time. Values above 1 favour AHB. The rows show geometric means over 12 signed 32-bit inputs.

| Elements | vs `3a1e209` | vs pdqsort | vs radix-2048 |
|---|---|---|---|
| 100,000 | 1.07× | 4.65× | 1.20× |
| 1,000,000 | 1.20× | 5.41× | 1.44× |
| 5,000,000 | 1.10× | 5.18× | 1.57× |

At 5M, tagged pages improved 2.15× and alternating blocks improved 1.38× over the previous header. Jitter with swaps took 15.72 ms (0.90×). Mixed-direction batches were nearly unchanged but still trailed radix-2048 (0.76× at 5M, 0.58× at 1M). Small differences in a single run may be noise.

To reproduce the comparison, run `make compare REF=3a1e209 ARGS="--set set7 100000 1000000 5000000"`. The harness checks the result against `std::sort` and takes the best of 31 rounds at 100,000 and nine at the larger sizes.

### Sixth set: after the dense-bulk split

Written before the dense-bulk split was implemented and timed once afterwards. Three of the twelve ("band in the middle", "weak band" and "99% one value") were chosen with that change in mind. 32-bit elements, 5M elements, AHB Sort time in milliseconds; "previous" is the version without the split and "radix-2048" an LSD radix sort with 11-bit digits (three passes).

| Input | AHB Sort | vs previous version | vs pdqsort | vs radix-2048 |
|---|---|---|---|---|
| Descending plateaus | 2.1 | 1.0x | 3.3x | 18.0x |
| Sorted and random elements, alternating | 13.9 | 1.0x | 6.9x | 1.03x |
| Powers of two | 3.6 | 1.0x | 6.5x | 7.2x |
| Sorted, 1% zeros | 9.0 | 1.0x | 7.5x | 2.1x |
| Riffle of two sorted halves | 19.1 | 1.0x | 4.0x | 0.84x |
| Band in the middle, 5% strays | 3.8 | 2.6x | 12.1x | 6.8x |
| Weak band, 60% | 19.3 | 0.97x | 3.1x | 1.2x |
| Squares modulo a prime | 11.6 | 1.0x | 6.9x | 1.6x |
| Blocks of 16 reversed | 7.8 | 1.0x | 5.3x | 4.3x |
| Drifting random walk | 22.0 | 1.0x | 2.9x | 0.85x |
| 99% one value | 3.0 | 2.9x | 1.3x | 12.5x |
| Coarse grid | 10.9 | 1.0x | 8.5x | 1.2x |

- **Against the previous version** the geometric mean is 1.18x at 5M, 1.21x at 1M and 1.20x at 100,000 elements. Two shapes gained (2.6x to 4.1x and 2.6x to 3.3x); nothing is more than 3% slower.
- **Against pdqsort** the geometric mean is 4.9x at 5M (5.1x at 1M, 4.2x at 100,000) and AHB Sort wins every shape at every size. The closest is "99% one value" (1.1x to 1.3x).
- **Against the three-pass radix sort** the geometric mean is 2.7x at 5M and 1M and 2.3x at 100,000.
- **Behind the radix sort:** "riffle of two sorted halves" (0.84x at 5M, 0.89x at 100,000), "drifting random walk" at 5M (0.85x), "weak band" at 1M and 100,000 (0.87x, 0.93x), and "sorted and random, alternating" at 100,000 (0.50x).

### Fifth set: after the per-pass loops

Timed once after the changes described under [Counters that wait on themselves](#counters-that-wait-on-themselves), against the version before them. 5M elements:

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

- **Against the version before it** the geometric mean was 1.19x at 5M, 1.22x at 1M and 1.24x at 100,000 elements, with a largest slowdown of 9%.
- **Against pdqsort** 5.4x at 5M, winning every shape at every size; **against the three-pass radix sort** 1.9x.
- **The earlier version on a hashed counter at 5M was twice as slow as the radix sort** (24.7 ms against 12.3), and was before. **Half few-distinct, half random** is 0.7x to 0.8x of the radix sort at every size, **two far bands at 1M** 0.68x and **strided permutation at 1M** 0.80x. The dense-bulk split left all of these unchanged.

### Shapes used for tuning

The four earlier sets found, in turn: bucket limits that made clustered and part-sorted data up to 2.5x slower; organ-pipe data that was not recognised as ordered; ordered shapes that were sent to the radix sort; and, in the fourth set, a bit-reversed counter that the radix route made 2.6x slower and descending runs that were three times slower than a radix sort. Each was fixed, and the conditions in [How It Works](#how-it-works-) are the result.

Geometric mean against the version before the per-pass loops, per set (the dense-bulk split has since added to the main benchmark and to set 1):

| Set | Shapes | 5,000,000 | 1,000,000 | 100,000 |
|---|---|---|---|---|
| Main benchmark | 6 | 1.02x | 1.20x | 1.21x |
| Set 1 | 16 | 1.34x | 1.33x | 1.38x |
| Set 2 | 16 | 1.08x | 1.10x | 1.13x |
| Set 3 | 12 | 1.14x | 1.08x | 1.06x |
| Set 4 | 12 | 1.49x | 1.43x | 1.29x |

The largest gains are descending runs (5.5x at 5M), an already descending array (4.3x), shuffled sorted runs (2.8x), a bit-reversed counter (2.6x), and arrays that are part sorted and part random (2.0x to 2.4x).

Two shapes are slower than before at 5M: "5000 distinct values" (0.76x, and 0.79x at 1M) and "low 16 bits zero" (0.86x). The first is a deliberate trade: after counting, a few thousand distinct values cannot be told apart from an array that is half duplicates, and sending both to the radix sort costs 1.3x on the one and gains 1.8x on the other.

Shapes that are still behind the three-pass radix sort: "one third one value" at 1M and 100,000 (0.63x), "sawtooth" at 100,000 (0.56x), "random walk" at 1M (0.61x), and "Cauchy tails", "log-uniform", "two clusters" and "half duplicates" at 100,000 (0.67x to 0.85x). "90% one value" and "Zipf-like" were behind pdqsort until the dense-bulk split.

## Stronger Baselines 🥊

`qsort` is an easy target, so `make baselines` times AHB Sort against `std::sort`, [pdqsort](https://github.com/orlp/pdqsort), [ska_sort](https://github.com/skarupke/ska_sort) (in place, and its out-of-place `ska_sort_copy`) and two LSD radix sorts: the byte-wise one from the main benchmark and one with 11-bit digits, which needs three passes instead of four. The build downloads the two third-party headers on first use. Both downloads and cached copies must match SHA-256 digests in the Makefile. `make compare REF=<revision>` adds an earlier version of the header to the same table.

Geometric mean of each sort's time divided by AHB Sort's, 32-bit elements (above 1 means AHB Sort is faster). "Tuning" is the six inputs of the main benchmark, "other" is set 3:

| Elements | Inputs | `std::sort` | pdqsort | ska_sort | ska_sort_copy | Radix-256 | Radix-2048 |
|---|---|---|---|---|---|---|---|
| 100,000 | tuning | 9.0x | 8.0x | 8.6x | 4.3x | 3.7x | 3.4x |
| 100,000 | other | 6.0x | 6.0x | 5.2x | 1.8x | 1.7x | 1.7x |
| 1,000,000 | tuning | 10.0x | 9.4x | 9.9x | 4.7x | 4.3x | 3.9x |
| 1,000,000 | other | 6.3x | 6.4x | 5.2x | 1.7x | 1.7x | 1.6x |
| 5,000,000 | tuning | 9.8x | 9.3x | 8.7x | 5.1x | 4.4x | 4.1x |
| 5,000,000 | other | 6.9x | 6.6x | 5.9x | 1.8x | 1.8x | 1.6x |

- **Comparison sorts:** across the original 86 shapes of the first seven sets, pdqsort is not ahead on any at 100,000 elements or more. Below that it can be: at 10,000 elements "sorted + 5% random tail" was 0.47x and "up, then down from the top" 0.68x.
- **Out-of-place radix sorts:** on wide data with no structure AHB Sort is level with the three-pass radix sort (1.03x to 1.10x), since it is doing the same work. It is ahead wherever there is order or repetition.
- **Where it wins:** narrow ranges (4x to 8x against the three-pass radix sort), few distinct values (4x to 6x), and ordered or run-structured data (2x to 4x).
- Sets 5 and 6 were independent when these measurements were made. Set 7 is the latest independent comparison.
- The radix sorts here are handed a scratch buffer allocated in advance, while AHB Sort allocates its own, which favours them slightly. One run on a busy machine; treat gaps under about 10% as noise.

## 64-bit Elements 📏

The earlier dense-bulk version was measured with `int64_t` elements over ten input patterns. Its geometric mean speedups were

- 17.9x faster than `qsort`
- 3.2x faster than an eight-pass byte-wise radix sort

At 5M elements (best of 7 runs, in milliseconds):

| Input | AHB Sort | `qsort` | Radix (base 256) | vs `qsort` | vs radix |
|---|---|---|---|---|---|
| Random, range 1000 | 2.41 | 174.89 | 21.22 | 72.6x | 8.8x |
| Random, range 1e9 | 13.84 | 418.53 | 21.59 | 30.3x | 1.6x |
| Nearly sorted | 13.94 | 168.31 | 43.43 | 12.1x | 3.1x |
| 100 distinct values | 3.52 | 107.36 | 41.25 | 30.5x | 11.7x |
| Exponential | 13.12 | 395.10 | 21.19 | 30.1x | 1.6x |
| Cluster + 1% outliers | 3.17 | 179.39 | 39.94 | 56.5x | 12.6x |
| Random, range 1e18 | 27.52 | 425.96 | 31.01 | 15.5x | 1.1x |
| Random, full 64-bit | 25.82 | 419.77 | 29.90 | 16.3x | 1.2x |
| 100 distinct over 1e18 | 4.32 | 122.80 | 76.91 | 28.5x | 17.8x |
| Exponential, scale 1e15 | 29.10 | 428.67 | 30.09 | 14.7x | 1.0x |

### Wider radix passes

The header at `50f6fcd` can sort 34–44 varying bits in four passes from 65,536 elements. For 45–64 bits it can use five or six passes from 1,048,576 elements. Smaller arrays in these ranges stay on the bucket route. The order and repetition checks still apply.

Run `make compare-wide REF=3a1e209 ARGS="100000 1048576 5000000"` to compare unsigned 64-bit keys with the previous header, a simple least-significant-digit (LSD) sort and a most-significant-digit (MSD) partition followed by AHB within each bucket. The harness rotates the running order, checks every result against `std::sort` and reports the best of eight rounds. Times in ms on the same ARM64 machine as set 7.

| Input | Elements | Current | Previous | LSD | MSD |
|---|---:|---:|---:|---:|---:|
| Uniform, 34 bits | 100,000 | 0.31 | 0.48 | 0.31 | 0.84 |
| Uniform, 64 bits | 1,048,576 | 5.49 | 5.11 | 5.81 | 7.24 |
| Uniform, 44 bits | 5,000,000 | 18.59 | 35.62 | 19.77 | 27.27 |
| Uniform, 55 bits | 5,000,000 | 23.92 | 35.76 | 24.99 | 27.52 |
| Uniform, 64 bits | 5,000,000 | 26.81 | 35.72 | 28.07 | 27.53 |
| Skewed, 64 bits | 5,000,000 | 30.54 | 44.44 | 33.37 | 39.43 |

Results depend on the input and seed. On the main benchmark's full-width signed generator, a separate paired run at 5M measured 27.19 ms against 26.61 ms for the previous header. The new route has a clearer advantage on the intermediate widths.

#### Sensitivity to the input sample

The [seven-seed comparison](#unsigned-64-bit-keys) uses starting states from `88172645463325252` through `88172645463325258`. Two earlier ARM64 runs at 5M both gave a median 1.38× for uniform 44-bit keys and 0.96× for uniform 64-bit keys.

For uniform full-width keys, the default seed gave the largest gain. Tracing the bucket route with the longer radix passes disabled showed 8,192 buckets for that seed and 1,024 for the other six. The sample determines whether the old route treats the data as evenly spread. The default-seed result therefore overstates the typical gain for this input.

## Native x86-64 results

The following results predate the digit sweep. Two GitHub Actions runs on Ubuntu used GCC 15.2 and `-O3 -march=native`. The [Intel Xeon 6975P-C run](https://github.com/ctoolbox/ahb-sort/actions/runs/48969200198) used the default seed. The [AMD EPYC 9V45 run](https://github.com/ctoolbox/ahb-sort/actions/runs/48970120744) used seven seeds for wide keys. Both compared the same sorting code with `3a1e209` on the same runner within each run. Ratios above 1 favour the current version. Runner load, compiler and processor all affect these results.

### Signed 32-bit keys on AMD

| Input | 100,000 | 1,000,000 | 5,000,000 |
|---|---:|---:|---:|
| Hashed counter | 1.72× | 0.79× | 2.88× |
| Low 16 bits clear | 0.99× | 5.21× | 4.87× |
| Half few-distinct, half random | 1.78× | 1.43× | 1.36× |
| Half duplicates | 2.06× | 0.84× | 1.06× |
| Set 7 geometric mean | 1.13× | 1.05× | 1.10× |

Set 7 at 5M improved by the same factor on ARM64 and AMD. The gains were uneven. At 1M the geometric means for sets 1, 3, 4 and 5 were 0.88×, 0.88×, 0.78× and 0.87× respectively on AMD. These sizes warrant a repeat before tuning.

### Unsigned 64-bit keys

Each entry is the median of seven ratios of previous time to current time, with the same input for each pair. Reproduce the comparison using `make compare-wide REF=3a1e209 ARGS="--seeds 7 100000 1048576 5000000"`. ARM64 used Apple Clang 21. The smaller size in this table is the threshold for five and six passes.

| Input | ARM64 1,048,576 | AMD 1,048,576 | ARM64 5M | AMD 5M |
|---|---:|---:|---:|---:|
| Uniform, 34 bits | 1.44× | 2.09× | 1.61× | 1.41× |
| Uniform, 44 bits | 1.35× | 1.82× | 1.39× | 0.74× |
| Uniform, 45 bits | 1.13× | 1.62× | 1.27× | 1.18× |
| Uniform, 55 bits | 1.08× | 1.45× | 1.09× | 0.60× |
| Uniform, 56 bits | 0.96× | 1.39× | 1.04× | 0.83× |
| Uniform, 64 bits | 0.93× | 1.26× | 0.97× | 0.57× |
| Skewed, 64 bits | 1.15× | 1.53× | 1.19× | 0.85× |

At 5M full-width random keys, AMD's median times were 98.28 ms for AHB and 56.17 ms for the previous header. The simple LSD implementation took about as long as AHB. Even with the same default seed, the two x86 runners disagreed. Intel measured 66.52 ms against 73.49 ms previously, while AMD measured 98.03 ms against 72.95 ms. These results motivated a comparison of digit widths on the same runner.

## Repeated keys and histogram output

[The native comparison](https://github.com/ctoolbox/ahb-sort/actions/runs/48985352534) measures `61837ad` against the merge at `0053735`. The two headers are compiled separately with the same flags and timed in alternating order. Ratios divide the old time by the new time, so values above 1 favour the change. Use `make compare-pair REF=0053735 ARGS="--set all 10000 100000 1000000 5000000"`.

### Eleventh set

The 12 inputs in `53119b5` were checked for correctness before tuning and timed once per platform afterwards. The table gives geometric means for those inputs. For context, the last column covers all 146 inputs, including the 134 already used for development.

| CPU | 10,000 | 100,000 | 1M | 5M | All inputs at 5M |
|---|---:|---:|---:|---:|---:|
| Apple Silicon, Apple Clang 21 | 1.48× | 1.46× | 1.43× | 1.43× | 1.04× |
| AMD EPYC 9V45, GCC 15.2 | 1.37× | 1.42× | 1.17× | 1.29× | 1.05× |

Three cases accounted for most of the gain on ARM64. Variable holds produced 15,780 runs at 5M. Thermostat used an 81-slot histogram and added one run length at a time. Falling steps started with equal keys and then descended, so a single reversal finished the sort without allocating. The other nine ARM64 ratios at 5M were between 0.98× and 1.13×.

| Held-out input, 5M | ARM64 | AMD |
|---|---:|---:|
| Variable holds | 3.61× | 9.36× |
| Thermostat | 3.66× | 1.13× |
| Falling steps | 4.66× | 1.74× |

### Earlier inputs

The first ARM64 comparison excluded set 11. The second included it. The all-input figures above use the per-input ratios rounded to two decimal places.

| Input | Keys | ARM64 | ARM64 repeat | AMD |
|---|---:|---:|---:|---:|
| Random plateaus | 10,000 | 4.41× | 4.39× | 4.80× |
| Random plateaus | 100,000 | 3.81× | 3.85× | 8.28× |
| Random plateaus | 5M | 4.27× | 4.09× | 12.70× |
| Asymmetric tails | 100,000 | 1.45× | 1.45× | 2.31× |
| Low 16 bits zero | 100,000 | 2.32× | 2.31× | 2.44× |
| Random walk | 5M | 1.95× | 1.94× | 1.83× |
| Alternating blocks | 100,000 | 0.85× | 0.84× | 1.00× |
| Periodic returns | 5M | 0.86× | 0.86× | 0.95× |

For random plateaus at 5M, the new sort orders 10,000 records, each storing a key and its run length. Peak AHB heap use fell from 35,621,408 to 625,000 bytes. This excludes internal storage used by the C library's `qsort`. At 10,000 keys the new header took 4.7 and 4.8 µs on ARM64. Trace the decisions separately with `make trace ARGS="--set set5 --set set9 --set set11 10000 100000 5000000"`.

In an isolated ARM64 test of 1M keys and 256 possible values, four independent counter arrays took 685.6 µs for runs of 500 compared with 285.8 µs for grouped updates. For independent random keys the original single counter array was fastest. The sparse loop also keeps the choice outside the per-key lookup. Testing for runs inside each lookup slowed the 100-distinct case to 0.72× at 5M in a trial.

Asymmetric tails, the compressed input with 16 fixed low bits and the random walk benefited from changing how short histogram bins are written. The loop can write four copies before checking whether a bin needs more. It advances by the true count, so subsequent bins replace the excess.

On ARM64, three extra comparisons measured 0.83–0.88× on alternating blocks at 100,000 and 0.86–0.92× on periodic returns at 5M. Both inputs kept the same outer decisions, allocation counts and peak bytes. Link order affected the ratios. With Apple Clang 21 and `-O3`, linking the previous object first gave 0.87× and 0.83× for alternating blocks. Linking the current object first gave 1.00× twice. For periodic returns the corresponding pairs were 0.89× and 0.93× versus 0.97× and 0.96×. These results warrant more profiling before changing dispatch.

The AMD runner measured 0.89× on swapped neighbours at 1M and 0.91× on the 10% sorted prefix at 5M. The AMD figures come from one runner and need repeating, especially for the largest gains and losses.

The 5M uniform range-1e9 case took 12.135 and 11.813 ms on ARM64, both 1.00× against the merge. At 5M uniform 64-bit keys the median of three paired ratios was 1.00× on ARM64 and 1.00× on AMD. Reproduce with `make compare-wide REF=0053735 ARGS="--seeds 3 100000 1048576 5000000"`.

## Sparse counting with outliers

[The native comparison](https://github.com/ctoolbox/ahb-sort/actions/runs/48983307849) measures `9113293` against `77f7d5d`, which already includes the bucket workspace changes. Ratios divide the previous time by the new time, so values above 1 favour the new header. Reproduce the signed comparison with `make compare-pair REF=77f7d5d ARGS="--set all 10000 100000 1000000 5000000"`.

### Tenth set

The 12 inputs in `d2ff249` were checked for correctness during development and timed once per platform after tuning. Each entry is the geometric mean across those inputs.

| CPU | 10,000 | 100,000 | 1M | 5M |
|---|---:|---:|---:|---:|
| Apple Silicon, Apple Clang 21 | 1.00× | 1.23× | 1.32× | 1.38× |
| Intel Xeon Platinum 8573C, GCC 15.2 | 1.04× | 1.28× | 1.38× | 1.50× |

Four inputs explain the gains at 5M. Growing catalog left 713,457 keys to sort after the distinct key limit was reached. Periodic returns scattered 48,091 misses through the array. Overlapping windows and 343 colors fit under the new 512-key limit. On ARM64 the other eight ratios ranged from 0.99× to 1.01×.

| Held-out input, 5M | ARM64 | Intel |
|---|---:|---:|
| Growing catalog | 3.09× | 3.57× |
| Periodic returns | 3.16× | 2.84× |
| Overlapping windows | 2.60× | 3.22× |
| 343 colors | 1.96× | 3.79× |

### Earlier sparse inputs at 5M

The first ARM64 run excluded set 10. Peak bytes count live AHB heap allocations on ARM64, excluding the input array. Use `make trace ARGS="--set set1 --set set2 --set set5 --set set7 --set set8 5000000"` to see which decisions account for them.

| Input | ARM64 | ARM64 repeat | Intel | Peak bytes before | After |
|---|---:|---:|---:|---:|---:|
| 300 distinct | 1.45× | 1.44× | 2.37× | 20,112,844 | 34,816 |
| 257 distinct | 1.12× | 1.17× | 1.88× | 20,272,772 | 34,816 |
| 200 distinct with 2% random tail | 2.64× | 2.59× | 3.22× | 28,392,504 | 490,912 |
| 200 distinct with 2% scattered outliers | 3.08× | 3.09× | 3.00× | 20,057,344 | 1,284,816 |
| Half few, half random | 1.90× | 1.93× | 1.39× | 20,057,344 | 10,090,624 |
| Near powers of two | 3.53× | 3.55× | 2.25× | 28,396,800 | 34,816 |
| Expanding range | 0.98× | 0.98× | 0.99× | 20,028,672 | 20,028,672 |

Previously the tail case discarded counts for 4,900,056 keys. The new sort handles just 99,688 remaining keys separately. With scattered outliers it gathers 99,694 misses, releases the temporary buffer and sorts those misses before merging. Sampling avoids allocating that buffer for the expanding range. A successful sparse sort on 100 distinct values costs an extra 1,024 bytes at 5M signed keys.

### Limits

At 10,000 keys the scattered case measured 0.90× on ARM64 and 0.86–0.90× in five follow-up runs. Random plateaus at that size measured 1.03× and 0.37× in the two ARM64 comparisons against `77f7d5d`. In a separate check of nine batches of 31 rounds, the median for the previous header varied between roughly 8 and 23 µs, while the new header stayed near 21–23 µs. The cause remains open.

On Intel, random plateaus and scattered outliers at 10,000 measured 0.88× and 0.93× respectively. Across the four sizes, “up, then down from top” measured 0.75–0.81×. At 1M, powers of two measured 0.84× and 100 distinct wide keys measured 0.85×. These are single-run results.

The 5M uniform range-1e9 input took 11.765 and 11.850 ms on ARM64. For 5M uniform 64-bit keys the median of three paired ratios was 1.00× on ARM64 and 1.00× on Intel. Run `make compare-wide REF=77f7d5d ARGS="--seeds 3 100000 1048576 5000000"`.

## Recursive bucket workspace

[The native comparison](https://github.com/ctoolbox/ahb-sort/actions/runs/48981347003) tests `c183a08` against the merged header at `150616d`. The public sort functions are unchanged. During distribution each key moves into scratch, so the corresponding original slice becomes available to sort that bucket. A child returns the buffer holding its result. The parent copies only the ranges that still need moving. A deeper call may still need a copy when the child finishes in the other buffer.

Sibling buckets reuse a counter table that grows on demand. A child never overwrites a parent's live offsets. Counting can also use this table. Sparse counting, dense-bulk splitting and radix sorting retain their own allocations. If a counter allocation fails, the input to that step is still intact and the sort can try another route or fall back to `qsort`.

### Allocations at 5M signed keys

The trace counts successful AHB heap allocations during a single sort. Peak bytes exclude the caller's array. Use `make trace ARGS="--set set1 --set set3 --set set4 --set set6 --set set8 5000000"`. The harness at `10ecee1` includes the allocation counter with the original header.

| Input | Allocations before | After | Peak bytes before | After |
|---|---:|---:|---:|---:|
| Descending runs | 1,270 | 3 | 35,624,284 | 35,623,664 |
| Four sine waves | 628 | 3 | 27,035,348 | 27,035,348 |
| Repeated runs | 730 | 13 | 36,777,928 | 36,777,928 |
| Two clusters | 198 | 2 | 27,033,692 | 27,033,692 |
| Riffle of two halves | 955 | 1 | 20,041,184 | 23,906,252 |

Reusing storage alone had little effect on elapsed time. The larger gains came from changing how the buckets finish. For two clusters, 197 children used their known range directly. For riffled halves the sort chose more, smaller buckets and finished in a single insertion pass. That cost about 3.9 MB more peak storage. Removing the bucket cap for all interleaved inputs slowed two rising streams on ARM64, so the larger table is limited to evenly spread, locally ordered streams.

### Ninth set

The 12 new inputs were committed before changing the sort. They were checked for correctness during development and timed once after tuning. Run `make compare-pair REF=150616d ARGS="--set all 10000 100000 1000000 5000000"`. Each ratio is the previous time divided by the new time, so values above 1 favour the change. The two C wrappers alternate running order. The harness checks results against `std::sort` and takes the best of 31 rounds below 1M or nine rounds otherwise.

Geometric means across the 12 held-out inputs follow. A single run and differences of a few percent are weak evidence of a general speedup.

| CPU | 10,000 | 100,000 | 1M | 5M |
|---|---:|---:|---:|---:|
| Apple Silicon, Apple Clang 21 | 1.04× | 1.01× | 1.02× | 1.02× |
| Intel Xeon 6975P-C, GCC 15.2 | 1.05× | 1.05× | 1.01× | 1.01× |

At 100,000, seven unequal bands reached 1.37× on ARM64 and 1.72× on Intel. Asymmetric tails reached 0.75× and 0.97× respectively. These shapes were held out for the set 9 comparison.

### Earlier inputs and tradeoffs

The ARM64 repeat excluded set 9. Both ARM64 measurements and the [Intel run](https://github.com/ctoolbox/ahb-sort/actions/runs/48981347003) used the same reference header and paired comparison.

| Input | Elements | ARM64 | ARM64 repeat | Intel |
|---|---:|---:|---:|---:|
| Two clusters | 100,000 | 2.11× | 2.00× | 2.59× |
| Missing readings | 100,000 | 1.80× | 1.83× | 1.59× |
| Alternating blocks | 100,000 | 0.80× | 0.85× | 1.00× |
| Riffle of two halves | 100,000 | 1.13× | 1.06× | 1.31× |
| Riffle of two halves | 5M | 1.39× | 1.39× | 1.10× |
| Descending runs | 5M | 1.19× | 1.10× | 1.11× |
| Repeated runs | 5M | 1.03× | 1.05× | 1.01× |
| 13 shard sequences | 5M | 1.05× | 0.86× | 0.87× |

Absolute times varied between runs. On ARM64 the 5M uniform range-1e9 input took 12.15 ms and 16.82 ms, within 2% of the reference in each run. For 5M uniform 64-bit keys the median of three paired ratios was 0.97× on ARM64 and 0.98× on Intel. Reproduce the wide comparison with `make compare-wide REF=150616d ARGS="--seeds 3 100000 1048576 5000000"`.

## Set 8 and radix partitioning

[The set 8 comparison](https://github.com/ctoolbox/ahb-sort/actions/runs/48974808571) measures `220efd9` against `50f6fcd`. The two headers are compiled as separate C translation units with identical flags. The C++ driver rotates their order and checks against `std::sort`. Use `make compare-pair` to time just the two headers or `make compare` to include the other sorts.

### Held-out signed inputs

Set 8 was written in `03d73fd` and first timed after the sorting code was fixed at `220efd9`. Its twelve shapes include counters from independent shards, missing readings, repeated runs, three page tags, a walk with resets and local reversals. The entries are geometric means of previous time divided by current time. Values above 1 favour the new header. Each sort gets 31 rounds below 1M and nine otherwise, with its best time used per input.

| CPU | 10,000 | 100,000 | 1M | 5M |
|---|---:|---:|---:|---:|
| Apple Silicon, Apple Clang 21 | 0.99× | 0.99× | 1.01× | 1.01× |
| AMD EPYC 9V45, GCC 15.2 | 0.99× | 1.00× | 1.02× | 1.00× |

These results are close to parity. At 5M, individual ratios ranged from 0.97× to 1.14× on ARM64 and 0.92× to 1.08× on AMD. The gains below come from specific workloads.

### Wide keys in the final header

Run `make compare-wide REF=50f6fcd ARGS="--seeds 3 1048576 5000000"`. Each time is the median of three seed-specific best times in milliseconds. Each speedup is the median of the three paired ratios. The final [AMD EPYC 9V45 run](https://github.com/ctoolbox/ahb-sort/actions/runs/48974808571) used GCC 15.2. Compare the two headers within each run since CPU and runner load can differ.

| 5M unsigned keys | AMD previous | AMD current | AMD speedup | ARM64 speedup |
|---|---:|---:|---:|---:|
| Uniform 34 bits | 41.72 | 41.61 | 1.00× | 0.99× |
| Uniform 44 bits | 85.41 | 46.88 | 1.82× | 1.01× |
| Uniform 45 bits | 51.87 | 51.86 | 1.00× | 1.00× |
| Uniform 55 bits | 104.82 | 50.43 | 2.08× | 1.01× |
| Uniform 56 bits | 74.56 | 74.20 | 1.00× | 1.00× |
| Uniform 64 bits | 108.62 | 54.75 | 1.98× | 1.00× |
| Skewed 64 bits | 125.70 | 76.83 | 1.64× | 1.15× |

At 1,048,576 keys the AMD ratios for uniform 44, 55 and 64 bits were 1.81×, 2.00× and 1.79×. The same three on ARM64 were 1.00×, 1.02× and 1.00×.

### Digit sweep

Run `make wide ARGS="--sweep --seeds 3 1048576 5000000"`. The sweep compares fixed digits of 8 to 11 bits and four combinations of partition and digit widths. For example, 9+10 means distributing by the high nine bits, then sorting each partition with 10-bit digits. The candidates share a histogram across partitions and alternate between the original array and one scratch allocation. They know the range from the first split. A skipped constant digit can change which buffer holds the result, so the final copy depends on the actual pass count.

Median milliseconds over three seeds at 5M uniform keys. These are experimental candidates in [the sweep at `03d73fd`](https://github.com/ctoolbox/ahb-sort/actions/runs/48973568127). Each measurement takes the best of five rounds. The ARM64 comparison used Apple Clang 21.

| CPU | Bits | Original | LSD 8 | LSD 9 | LSD 10 | LSD 11 | 9+10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| AMD EPYC 9V74 | 44 | 105.69 | 69.60 | 68.17 | 71.82 | 106.48 | 62.55 |
| AMD EPYC 9V74 | 55 | 127.54 | 80.33 | 86.16 | 82.68 | 129.83 | 67.37 |
| AMD EPYC 9V74 | 64 | 137.78 | 89.87 | 92.29 | 91.14 | 136.46 | 76.97 |
| Apple Silicon | 44 | 19.77 | 25.49 | 22.14 | 24.06 | 20.55 | 23.42 |
| Apple Silicon | 55 | 24.94 | 29.42 | 36.11 | 27.26 | 26.22 | 25.95 |
| Apple Silicon | 64 | 28.00 | 32.97 | 39.31 | 32.88 | 29.66 | 31.32 |

At 1,048,576 keys on the same AMD runner, a flat 10-bit sort took 11.18 ms for 64-bit keys versus 12.07 ms with partitioning. The size cutoffs are heuristics. The timings alone do not identify which part of the memory hierarchy caused the difference.

The header uses 10-bit digits on x86-64 when the original schedule would take at least four passes of 11 bits and there are at least 2²⁰ keys. From 2²² keys, it partitions those inputs first. This affects 41–44, 51–55 and 61–64 varying bits. A full-width sort of 5M 64-bit keys allocates 40,030,720 bytes once, including 512 partition counters and seven tables of 1,024 counters. Other targets keep the earlier digit schedule. Define `AHB_SMALL_DIGITS` as 0 or 1 before including the header to compare schedules.

[An intermediate run on an Intel Xeon Platinum 8573C](https://github.com/ctoolbox/ahb-sort/actions/runs/48974161120) measured 1.54×, 1.75× and 1.79× speedups for 5M uniform 44-, 55- and 64-bit keys respectively. The same run tried four 8-bit passes for 31–32 bits. That change slowed the 5M hashed counter to 0.74× and uniform 31-bit keys to 0.86×, so the final version retains three passes.

### Classification and short tails

Speedups on ARM64 against `50f6fcd` using `make compare-pair REF=50f6fcd ARGS="--set all 10000 100000 1000000 5000000"`. At 10,000 elements the two short-run cases also beat pdqsort in a separate full comparison by 4.76× and 9.18× respectively.

| Input | Elements | Speedup |
|---|---:|---:|
| Sorted with 5% random tail | 10,000 | 10.43× |
| Rising then descending from the top | 10,000 | 13.66× |
| Alternating sorted and random | 100,000 | 1.58× |
| Cauchy tails | 100,000 | 1.52× |
| Riffle of two halves | 100,000 | 0.82× |
| Tagged pages | 100,000 | 1.00× |
| Sawtooth | 1M | 2.31× |
| Random walk | 1M | 2.49× |
| Two far bands | 1M | 2.52× |
| Mixed direction batches | 1M | 2.23× |
| Mixed direction batches | 5M | 1.76× |
| Expanding range | 5M | 1.32× |

On the final AMD run, 1M sawtooth improved 3.31×, random walk 2.34× and mixed batches 2.49×. Set 4 at 1M averaged 1.02× against `50f6fcd`. Some inputs lost ground. At 1M, 100 distinct wide keys and powers of two measured 0.87× and 0.86×. At 100,000, blocks of 16 reversed measured 0.80×.

On ARM64, riffle and tagged pages still take the same routes. Earlier runs at 100,000 gave 0.76–0.86× for riffle and 0.84–1.00× for tagged pages. The 5M uniform range-1e9 input took 11.89 ms.

## Performance Summary 🎯

1. **Where it shines**
   - Narrow value ranges: AHB Sort switches to a counting sort, about 100x faster than `qsort` from 100,000 elements up
   - Few distinct values, however far apart: a small hash table counts them, about 10x faster than radix sort at 5,000,000 elements
   - Ordered data and data made of sorted runs, rising or falling: 2x to 4x faster than a three-pass radix sort
   - A dense bulk with a few values far away (a cluster with outliers, one dominant value): counted in one pass, 7x to 13x faster than a three-pass radix sort
   - Against `std::sort` and pdqsort: 4x to 9x faster on average

2. **Where it is level or loses**
   - Wide data with no order or repetition (random, exponential, Gaussian): radix sorted, 1.3x to 1.6x faster than a byte-wise radix sort and level with a three-pass one
   - Some interleaved streams and large skewed inputs remain sensitive to the sample. See the [roadmap](ROADMAP.md).

3. **Caveats**
   - `qsort` calls its comparator through a function pointer, so it is a slow baseline; an inlined comparison sort would be closer. The radix sort is a plain byte-wise one. [Stronger Baselines](#stronger-baselines-) has both.
   - The main benchmark uses the inputs the sort was tuned on; see [Inputs Outside the Tuning Set](#inputs-outside-the-tuning-set-).
   - The benchmark sorts `int` arrays whose values are all non-negative and at most 1e9, because the original bucket sort baseline cannot handle wider ranges. AHB Sort itself handles the full range of every supported type, and the tests cover it.
   - The thresholds were tuned on Apple Silicon. The [x86-64 measurements](#native-x86-64-results) show how the effect can change with array size and processor.
   - The strategy is chosen from a sample of 64 elements, so it can be wrong. The result is always correctly sorted; a wrong guess only costs speed. About 1 in 12 evenly spread inputs fails the evenly-spread test by chance. "Random, full 64-bit" at 1,000,000 elements looks like one such case in the benchmark (7.2 ms, against 5.0 ms for "Random, range 1e18").

## How It Works 🔍

AHB Sort is built on the foundation of bucket sort but incorporates several optimizations and adaptive strategies:

1. **Initial Checks**
   - Handles edge cases (empty or single-element arrays)
   - Detects already sorted sequences and reverses descending sequences, including those that start with equal keys
   - From 1,024 elements, checks for a rising prefix covering at least a quarter of the input. If the remaining run descends from the peak and the two ranges do not overlap, reverses just the final run. Below 65,536 elements, a tail of at most n/8 keys can instead be sorted separately and merged backwards into the prefix.
   - Uses insertion sort for small arrays (n ≤ 16)
   - Finds the minimum and maximum in one pass

2. **Sampling**
   - For arrays of 1,024 elements or more, looks at 64 evenly spaced elements
   - *Evenly spread*: no two samples are equal and every eighth of the value range holds at least three of them
   - *Repeats*: two samples are equal, so there may be few distinct values
   - If at least 48 samples equal their immediate neighbour, the dense and sparse counting loops add the length of each run of equal keys in a single update.
   - *Nearly sorted*: at least 48 of the 63 neighbouring samples are already in order, or at least 48 of the 64 samples are in order with the element right after them (which catches arrays made of sorted runs), or the samples change direction at most 7 times (which catches long rising and falling stretches). Random data gives about 32, 32 and 41
   - *Locally ordered*: at the same 64 places, windows of four consecutive elements are mostly monotone, or nearly every element is smaller than the one eight places on (or nearly every one larger). This is what separates data that arrives in order from data that is only sorted in the large
   - *Interleaved* means neighbours are far apart in value, yet the array is ordered at a longer stride. The two-stream test also requires at least 32 of 64 stride-two differences to be within 1/64 of the span. An even sampling stride can miss disorder in the other stream, so a strong signal in one stream triggers a check of the other.

3. **Dense Bulk with a Wide Rest**
   - For arrays of 4,096 elements or more: if 48 of the 64 samples fit in a band narrower than an eighth of the element count and than a sixteenth of the whole range, counts the elements in the band and copies the rest aside in one pass, sorts the rest on its own, and writes everything back in order
   - Uses four sets of counters in turn, so that a value that repeats does not make each update wait for the one before
   - Gives up, with the array untouched, if more than half the elements turn out to lie outside the band

4. **Counting Path for Narrow Ranges**
   - Counts each value and writes the values straight back when there are at most n possible values. For uneven inputs below 65,536 elements this limit is 2n.
   - For wider ranges at 4,096 elements or more, check whether the sample shares low bits. If removing those bits would fit a histogram of at most n slots, verify the entire array first. Count shifted offsets from the minimum and restore the suffix on output. This also handles a shared nonzero tag.
   - When the histogram has at least `floor(n / 4)` slots, write four copies of each key while at least four positions remain. Advance by its true frequency and fill any extra copies. Later writes overwrite unused copies. The last zero to three positions use the ordinary loop.

5. **Wide Ranges with Repeated Keys**
   - If at least 60 of 64 samples match their next neighbour, try to store each consecutive run as a key and length. Stop if the first 32 runs average fewer than 64 keys or if more than `floor(n / 64)` records are needed. The input stays intact on rejection or allocation failure. On success, `qsort` orders just the records and the sort expands them into the input.
   - If the input still needs sorting and the sample has repeats, count distinct keys in a 4,096-slot hash table. The distinct key limit is `floor(n / 32)` clamped to 256–512. Sort those keys by insertion and expand their counts.
   - At 16,384 elements or more, keep the counts if the first key beyond the limit appears after at least half the input. Sort the remaining suffix and merge it in place. The number of counted keys left always equals the distance between the write position and the unread suffix.
   - For an earlier overflow after at least 4,096 keys, probe 64 positions in the remainder. If at most eight probes miss, keep counting hits and gather misses in a buffer of `floor(n / 16)` keys. Copy them to the suffix only on success, then release the buffer before sorting the suffix.
   - If the sample rejects the attempt, the buffer fills and another key misses, or allocation fails, the input is still intact for another route.

6. **Radix Path**
   - For spans up to 33 bits, the direct route starts at 1,024 elements or 65,536 when evenly spread. [Wider spans](#wider-radix-passes) have higher thresholds.
   - Prefer buckets for locally ordered or interleaved data or a middle half of the sample spanning fewer than n/8 values. For fewer than 65,536 keys, also prefer buckets if the sample occupies fewer than 32 of 8,192 slices. From 2²⁰ keys the cutoff is eight slices. In between, clustering alone does not block radix.
   - At 65,536 elements or more, check 256 more samples for repeats if the first 64 had none. If either sample shows repeats and radix is otherwise suitable, hash 4,096 sampled keys into a 512-byte bitmap. At least 1,536 occupied bits suggest enough diversity to try radix directly.
   - Locally ordered runs can sweep across the range repeatedly. When neighbours are usually close but at least 48 sampled windows move over 1/1,024 of the span in eight steps with varying increments, require 2,048 occupied bitmap bits to use radix. This protects periodic waves and fixed strides.
   - Sort offsets from the minimum in up to seven passes of at most 11 bits. Count the low digits together, skipping constant digits during distribution. See [the digit sweep](#set-8-and-radix-partitioning) for the x86-64 settings.
   - Use two alternating sets of counters for one to three passes, or one set for four to seven passes. Select each pass's loop from how often neighbours share a digit (see [Counters that wait on themselves](#counters-that-wait-on-themselves)).

7. **Bucket Path**
   - Aims for n / 2 buckets, or n buckets for evenly spread data
   - For more than 2²¹ elements, the usual limits are n / 4096 for evenly spread data and 8,192 for other data. When the evenly spread input also shows both local order and interleaving, use n / 4 to keep the individual buckets small.
   - Skip that limit for nearly sorted data, which already fills buckets in sequence, or if the sample hits fewer than 32 of the 8,192 buckets, where narrow buckets isolate clusters quickly.
   - Rounds the bucket width up to a power of two, so the bucket index is a single shift
   - Counts, computes offsets, then distributes into one scratch buffer, with the loop for each chosen from how often neighbours share a bucket
   - **Second thoughts after counting:** the bucket sizes are then known exactly. If the data is not locally ordered or interleaved, the range fits the radix path, and the sizes show that finishing will be slow, the array goes to the radix path before anything has been moved. "Slow" means more than 512 buckets hold over 64 elements and the sum of squared sizes exceeds 32n; or, where the bucket count was limited, more than 512 buckets are in use

8. **Finishing the Buckets**
   - Finish small buckets by insertion. Larger buckets use a narrower value range and borrow the corresponding slice of the original array. Siblings reuse a table of counters. Each active recursion level retains its own boundaries.
   - A bucket of at least 256 keys whose endpoints differ can go directly to counting when its power-of-two width is at most its size. Its index gives the lower bound. This skips another min/max scan and sample.
   - A bucket that looks descending (first element above the middle one, middle above the last) is turned round first
   - If every bucket holds at most eight elements, or at most 64 on evenly spread data, finish the whole array in one insertion pass. Neighbouring buckets are already ordered.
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
- One root allocation for bucket data and positions, with separate reusable counter tables for recursive levels
- One 32-bit counter per bucket: it holds the bucket's size, then its write position, and ends up marking where the next bucket starts
- Falls back to the C library’s `qsort` if bucket allocation fails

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
- An early experiment sharing only the data buffer showed no measurable speedup. The [current approach](#recursive-bucket-workspace) also reuses counters and avoids copying completed slices.
- Trying an insertion sort with a limited number of moves before anything else: slower on every input tested, including nearly sorted ones
- A variance-based bucket count (the original design): slower than a fixed n / 2
- Bucket boundaries taken from the sample's distribution, so that skewed data fills the buckets evenly: 12-20% faster on skewed data, 15% slower on uniform data, and far behind the radix route on both
- Leaving the radix route when its digit counts come out almost exactly equal (the bit-reversed counter case): faster at 5M elements, slower at 1M
- An earlier trial of counting sort for nearly sorted data under 2n was 1.5× slower. Recheck that decision with the new histogram output loop.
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
make check-baselines  # sanitized comparison on all 146 inputs at 20,000
make trace ARGS="--set set5 5000000"  # inspect decisions without timing
make wide ARGS="1000000 5000000"     # 64-bit LSD and MSD alternatives
make wide ARGS="--sweep --seeds 3 1048576 5000000"
make compare-wide REF=50f6fcd ARGS="--seeds 3 1048576 5000000"
make compare-pair REF=0053735 ARGS="--set set11 10000 100000 1000000 5000000"
make baselines  # comparison against std::sort, pdqsort, ska_sort and two radix sorts
make compare REF=origin/main ARGS="--set all"   # the same, with an earlier version alongside
```

### Tracing decisions

Define `AHB_TRACE` as a callback macro before including the header. Each call supplies an event name string and two `size_t` values. The default build has no trace state. See `experiments/baselines.cpp` for the collector used by `make trace`.

- `enter` and `leave` carry the element count and element size. Their nesting gives recursion depth.
- `allocate`, `release` and `allocation_failed` report byte counts. Zero requested bytes indicates arithmetic overflow. Peak memory covers live AHB heap allocations and excludes the caller's array, stack and library `qsort`.
- `allocs` counts successful allocations across all calls. `reused` counts requests served by an existing counter table. `known` counts attempts to use a parent bucket’s bounds directly.
- `stream_buckets` reports the element count and target bucket count. `final_insertion` reports the element count and the largest bucket.
- `occupancy` reports total and used buckets. `buckets` reports the element count and largest bucket. `radix` reports the element count and planned passes. Constant digits may be skipped. `partition` reports the element count and number of high-bit partitions.
- `runs` reports the input size and number of records. `runs_rejected` reports the size and number of keys scanned. `count_runs` and `sparse_runs` identify grouped updates. `write_four` reports the input size and histogram width.
- `sparse` reports the element count and number of distinct keys. `sparse_tail` gives the count and suffix length. `sparse_spill` and `spill_rejected` give the count and number of misses gathered or encountered at rejection.
- `merge_tail` reports the element count and copied tail length. `reverse_tail` reports the element count and the first index reversed.
- `compressed` reports the count and low bits removed. `diversity` reports the count and occupied bitmap bits. Other events identify decisions such as `local_order`, `interleaved`, `clustered`, `crowded` and `fallback`.

The [native benchmark workflow](.github/workflows/benchmark.yml) runs manually or on changes to benchmark code and build inputs on the `codex/native-benchmarks`, `codex/bucket-workspace` and `codex/repeated-keys` branches. Its summary records the x86-64 runner, compiler and comparisons of both headers on the same machine. Timing is kept separate from trace collection and CI correctness checks.

## Future Improvements 🔮

The planned work, in order, is in [ROADMAP.md](ROADMAP.md): the known slow cases first, then keeping the check harnesses in the repository, then the remaining optimization ideas.

## Contributing

Feel free to experiment with the code and submit improvements. This is a learning project aimed at understanding sorting algorithm optimization techniques.

## License

MIT - see [LICENSE](LICENSE).

---

*Exploring the limits of sorting algorithm optimization*
