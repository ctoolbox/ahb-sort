# Roadmap

What is left to do on AHB Sort, in the order it is planned. Numbers quoted here
were measured on an Apple M3 Max at 5,000,000 32-bit elements unless stated
otherwise; the README has the full tables.

## Rules for any change

- Repeat a benchmark before trusting a gain of less than about 15%. Run-to-run
  noise on the development machine is about 10%.
- A shape that was used to tune or fix the sort no longer counts as an
  independent check. Time new shapes once, before changing anything in
  response.
- Every new code path gets a test pattern and an allocation-failure case.

## 1. Known slow cases

- [ ] **Descending runs of 1,000.** 60 ms, 3x slower than a three-pass radix
  sort. The sample marks the data as ordered and keeps the bucket route, but
  descending runs reach the final insertion pass in the worst order. Idea:
  treat descending runs separately from ascending ones.
- [ ] **Bit-reversed counter.** 32 ms, 2.6x slower than the version before the
  radix route (12 ms). It looks random to the sample, so it is radix sorted,
  and the plain radix sorts are equally slow on it. The cause is not known:
  profile first. Bailing out when digit counts come out nearly equal was
  tried; it helped at 5M and hurt at 1M.
- [ ] **Repeated values over a wide range.** "One third one value" is 0.6x and
  "half duplicates" 0.67x against the three-pass radix sort. The sample sees
  repeats and keeps the buckets where the radix sort would win.
- [ ] **Heavy tails.** Cauchy-distributed values are 0.64x against the
  three-pass radix sort.
- [ ] **Smaller arrays.** At 100,000 elements "three clusters" is 1.25x slower
  and "sorted, 25% random" 1.14x slower than the version before the radix
  route.

## 2. Measurement that stays in the repository

- [ ] Check in the four shape sets and their timing harnesses. They exist only
  as scratch files today.
- [ ] Check in the randomized comparison against `qsort` (all four element
  types, ranges of 8 to 64 bits, values at the type limits).
- [ ] Build the `baselines` target in CI.
- [ ] Bring `experiments/variant_bench.c` in line with the header: either add
  the radix route as an option or retire its "current" variant.
- [ ] Write a fifth shape set and keep it unseen until the items in section 1
  are finished.

## 3. Remaining ideas from the external analysis

- [ ] **Varying-bits analysis.** OR and AND all values during the min/max pass
  and let the radix route drop bits that never change. Cheap, helps
  stride-aligned data, and may bear on the bit-reversed counter.
- [ ] **Caller-supplied workspace.** An entry point that takes a scratch
  buffer, so a caller can sort without any `malloc`. An API addition, not a
  speed-up.
- [ ] **Timing on a second machine.** The bucket limits, the 11-bit digit and
  the size thresholds were all tuned on one CPU. Time the sort on an x86
  machine before deciding whether cache sizes need to be read at run time.
- [ ] **Cache sizes read at run time**, for the bucket limits and the counting
  threshold. Only if the previous item shows the constants do not carry over.
- [ ] **SIMD sorting networks for small buckets, and prefetching.** Lowest
  priority: the radix route replaced small-bucket sorting on wide data, where
  these would have helped most, and they are platform-specific in a header
  that is portable C today.
- [ ] **Check the analysis's speed targets** against the current numbers.

## 4. Further out

- [ ] Sorting records by an integer key, not only bare integers.
- [ ] Parallel sorting of large arrays.

## 5. Open questions

- **What the project is.** On wide data AHB Sort is now a range-adaptive radix
  sort, with the bucket sort kept for structured input. Decide whether the
  name and the README's framing should follow.
- **64-bit values wider than 33 bits** still take the bucket route (1.0x to
  1.2x against a byte-wise radix sort). A fourth and fifth radix pass, or a
  most-significant-digit split first, has not been tried.

## Done

- Bucket limits above 2^21 elements, sparse counting for few distinct values,
  counting up to a range of `n` when the data is evenly spread.
- Recognition of ordered input from the sample: rising and falling stretches,
  sorted runs, organ-pipe shapes.
- Radix route for wide data with no order or repetition.
- Stronger baselines: `std::sort`, pdqsort, ska_sort and two radix sorts.

## Tried and not adopted

- Software write combining: no gain on this machine.
- A budgeted insertion pass for nearly sorted input.
- Shared scratch space across recursive calls.
- Rank prediction (bucket boundaries from the sample's distribution): 12–20%
  faster on skewed data, 15% slower on uniform data.
- Leaving the radix route when digit counts are nearly equal.
