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

## 3. Optimization ideas

These come from two external reviews of the code. The second review read the
version before the radix route existed, so each item says where it stands now.
Listed in the order they will be tried.

- [ ] **Bit-range compression.** OR and AND all values during the min/max
  pass to find the bits that never change. If the low bits are constant,
  shift them out: values with 16 zero low bits become a 65,536-slot counting
  sort where two radix passes are used today. Cheap to add, helps aligned
  addresses, quantized values and timestamps, and may bear on the
  bit-reversed counter.
- [ ] **Keep the work when the sparse sort gives up.** Today a 257th distinct
  value throws away everything counted so far. Keep the counted prefix, sort
  only the rest, and merge. Aimed at the repeated-value losses in section 1.
- [ ] **Alternate source and destination buffers in the bucket route**
  so that recursive calls write their result where it is needed, with one
  scratch allocation and no copy back. The radix route already works this
  way; the bucket route still allocates per recursive call and copies the
  whole array back. An earlier attempt at shared scratch alone showed no
  gain, so measure before adopting.
- [ ] **Pass the known range down to recursive calls** in place of a new
  sorted check, min/max scan and sample for every bucket. Matters less than
  when it was proposed, because wide uniform data no longer recurses, but it
  still applies to clustered and skewed data on the bucket route.
- [ ] **Sweep the bucket-route constants**: buckets at the top level,
  elements per bucket, the insertion threshold, and the 2^21-element switch.
  The switch is abrupt (about two million buckets just below it, about 512
  just above) and counts elements, so 64-bit arrays switch at twice the
  memory. Try a rule based on bytes of working set.
- [ ] **Independent counter lanes** in the dense counting path and the sparse
  path: several histograms filled in turn and summed afterwards, to break the
  dependency when the same counter is hit repeatedly. Low effort; the
  narrow-range input is already the fastest case, so the gain may be small.
- [ ] **Timing on a second machine.** Every constant was tuned on one CPU.
  Time the sort on an x86 machine before deciding whether cache sizes need
  to be read at run time.
- [ ] **Cache sizes read at run time**, only if the previous item shows the
  constants do not carry over.
- [ ] **Caller-supplied workspace.** An entry point that takes a scratch
  buffer, so a caller can sort without any `malloc`. An API addition, not a
  speed-up; easier once buffers alternate.
- [ ] **Sort tiny buckets during distribution.** With one bucket per element,
  about 74% of buckets hold zero or one element and 92% at most two, so
  fixed compare-and-swap steps could replace the insertion pass.
  Experimental, and it now applies only below 65,536 elements, where spread
  data still takes the bucket route.
- [ ] **SIMD sorting networks for small buckets, and prefetching.** Lowest
  priority: platform-specific in a header that is portable C today.
- [ ] **Audit allocation sizes for 32-bit `size_t`.** The bucket route checks
  the sum of its two sizes but not the multiplications before it, and the
  radix route checks neither. An overflow needs an array close to the size
  of the address space, so this is a check to write down, not a known bug.

Targets set by the second review, for wide random data at 5M elements:

- [x] Under 15 ms, level with a radix sort: now 12.0 ms.
- [ ] Under 10 ms, set as a research goal.

## 4. Further out

- [ ] Sorting records by an integer key, not only bare integers.
- [ ] Parallel sorting of large arrays.

## 5. Open questions

- **What the project is.** On wide data AHB Sort is now a range-adaptive radix
  sort, with the bucket sort kept for structured input. The second review
  argued against exactly this ("I wouldn't simply add radix sort as a
  fallback") and for building on four principles: shrink the value space,
  shrink the number of distinct keys, keep memory access local, and stop
  partitioning early. The radix route was added because it halved the time on
  wide data. Decide whether to keep it as the answer there, or treat it as
  the bar that a bucket-based design has to reach, and whether the name and
  the README's framing should follow.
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
