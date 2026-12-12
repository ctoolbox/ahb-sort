# Roadmap

The latest comparisons use `3a1e209` as the baseline on Apple Silicon with Apple Clang 21 and on Intel and AMD Linux runners with GCC 15.2. The [README](README.md) records the measurements and commands. Earlier open items retain the numbers that motivated them.

## Review follow-up

- [x] Guard the combined radix, dense-bulk and bucket allocations against overflow. Exercise boundary arithmetic without allocating huge arrays. Fix the fuzzer's size limits and the signed-wide benchmark generator.
- [x] Add optional route, occupancy, depth, peak workspace and fallback tracing. Verify the crowded-bucket failure path for all four types.
- [x] Write set 7 before changing dispatch. Run it once after tuning. Keep the results independent until the next round.
- [x] Check stride-two distances and estimate diversity for mixed inputs.
- [x] Verify shared low bits before counting compressed offsets.
- [x] Compare four to six radix passes with an MSD partition. Keep additional passes for large inputs and leave the MSD variant in `experiments/wide.cpp`.
- [x] Run the [native x86-64 workflow](.github/workflows/benchmark.yml) on Intel and AMD and [compare with ARM64](README.md#native-x86-64-results). The results differ across machines and sizes. Keep the existing thresholds pending more measurements.

## Rules for any change

- Repeat a benchmark before trusting a gain of less than about 15%. Run-to-run
  noise on the development machine is about 10%.
- A shape that was used to tune or fix the sort no longer counts as an
  independent check. Time new shapes once, before changing anything in
  response.
- Every new code path gets a test pattern and an allocation-failure case.

## 1. Known slow cases

Against a three-pass radix sort unless stated; below 1 means AHB Sort is slower.

- [ ] **Set 7.** Mixed-direction batches reached 0.58× at 1M and 0.76× at 5M against radix-2048. Alternating blocks reached 0.80× and the expanding range 0.61× at 100,000. Jitter with swaps reached 0.90× against the previous header at 5M. Repeat before drawing conclusions.
- [ ] **Large wide keys on AMD.** At 5M the seven-seed median speedups against `3a1e209` were 0.74×, 0.60× and 0.57× for uniform 44-, 55- and 64-bit keys. These widths all use 11-bit digits. Compare 9-, 10- and 11-bit digits with bucket partitioning on the same machine before changing dispatch. Repeat the 1M signed 32-bit tests as well, especially set 4 (0.78×).
- [x] **Full-width keys near the six-pass threshold.** Checked seven seeds at and around 1,048,576 on ARM64. At that size the median speedup against `3a1e209` was 0.93× on ARM64 and 1.26× on AMD. A higher threshold could hurt AMD.
- [ ] **Many narrow clusters.** "Sawtooth" (1,000 clusters) is 0.56x at
  100,000 and 0.79x at 1M. The array arrives in rising order, which blocks
  the exit to the radix route, but each bucket then holds elements from
  thousands of cycles.
- [ ] **Heavy tails and skew at 100,000 elements.** "Cauchy tails" 0.67x,
  "log-uniform" 0.73x, "two clusters" 0.73x, "two far bands" 0.68x at 1M.
  At these sizes fewer than 512 buckets are crowded, so the exit to the
  radix route does not fire.
- [ ] **"Random walk" at 1M**: 0.61x. Not looked into.
- [ ] **Behind pdqsort at 10,000 elements:** "sorted + 5% random tail"
  (0.47x) and "up, then down from the top" (0.68x). Small arrays have had
  little attention so far.
- [ ] **Found by the sixth shape set, not looked into:** "riffle of two
  sorted halves" (0.84x at 5M), "drifting random walk" at 5M (0.85x), "weak
  band, 60%" at 1M (0.87x), and "sorted and random, alternating" at 100,000
  (0.50x).
- [ ] **A few thousand distinct values** ("5000 distinct"): 0.76x of the
  previous version at 5M. A deliberate trade against arrays that are half
  duplicates, which look the same after counting.
- [ ] **Radix passes on data a few places out of position.** A radix sort,
  ours included, takes 25 to 50 ms at 5M on `i * 64 + noise`, against 12 ms
  for random data. The sort avoids the radix route there, but the cause is
  not understood.

### Improved cases

- [x] A hashed counter now takes radix directly, reaching 11.60 ms at 5M (2.34× faster). A stride-two rise only provides evidence for two streams when the two values are also close together.
- [x] Mixtures with many distinct keys now use a bitmap to decide whether to try radix early. At 1M, one third one value improved 1.86×, half few-distinct and half random improved 1.63×, and half duplicates improved 1.28×.
- [x] Keys with the low 16 bits clear improved 3.88× at 5M. The verified compression path uses a histogram of 32,768 slots on this input.
- [x] Data dominated by one value or one narrow band ("cluster + 1%
  outliers" 19.6 ms to 2.3 ms at 5M, "90% one value" 23.2 to 3.9, "Zipf-like"
  18.6 to 2.6): the dense-bulk split.
- [x] Bit-reversed counter: 31.9 ms to 11.9 ms at 5M.
- [x] Descending runs of 1,000: 59.9 ms to 10.8 ms at 5M.
- [x] Cauchy tails, half duplicates and one third one value at 5M: 1.6x to
  1.8x faster, now level with the radix sort.

## 2. Measurement that stays in the repository

- [x] The tuning inputs and seven additional sets are in `experiments/baselines.cpp`. Select them with `--set` and compare an earlier header with `make compare REF=<revision>`.
- [x] The randomized comparison against `qsort` is `make fuzz`.
- [x] CI runs `make fuzz`, builds the baselines program and checks every
  sort's output on all shape sets at 20,000 elements.
- [ ] Bring `experiments/variant_bench.c` in line with the header: either add
  the radix route as an option or retire its "current" variant.
- [x] The baselines program sorts several copies of a small array in a row,
  so sizes below 100,000 can be timed.
- [ ] Prepare an eighth independent set before addressing the set 7 results.
- [ ] Small arrays shift by 5% to 20% with unrelated code changes ("two
  rising, interleaved" below 4,096 elements got 10% to 20% slower when the
  dense-bulk function was merely added to the file). Find out whether it is
  code layout, and whether it shows on another compiler.

## 3. Optimization ideas

These come from two external reviews of the code. The second review read the
version before the radix route existed, so each item says where it stands now.
Listed in the order they will be tried.

- [x] **Bit-range compression.** Check the sample first. Scan the full array for differing bits only when compression could enable counting.
- [ ] **Keep the work when the sparse sort gives up.** Today a 257th distinct
  value throws away everything counted so far. Keep the counted prefix, sort
  only the rest, and merge. This might help inputs with a long repeated prefix.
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
- [x] **Independent counter lanes**: done for the radix route (two sets of
  counters) and, as loops chosen per pass, for the bucket route.
- [ ] **The same for the counting and sparse paths**, where a repeated value
  still makes each update wait on the last.
- [x] **Split off a dense bulk**: done, see "Improved cases" in section 1.
- [ ] **A weaker bulk.** The split needs 75% of the sample in the band; "weak
  band, 60%" and "one third one value" fall short of that. The latter now benefits from the diversity check.
- [x] **Timing on other machines.** Completed native GitHub Actions benchmarks on an Intel Xeon 6975P-C and an AMD EPYC 9V45.
- [ ] **Cache sizes read at run time.** First isolate the effect of working set size, digit width and compiler on repeated runs. The current measurements do not identify the cause of the platform differences.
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
- [x] Check workspace sizes and test the largest representable sums. Still run a full build on a 32-bit target when one is available.

Targets set by the second review, for wide random data at 5M elements:

- [x] Under 15 ms, level with a radix sort: now 11.6 ms.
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
- **64-bit dispatch thresholds.** The extra passes help most at intermediate widths. Gather more distributions and seeds before changing the five- and six-pass cutoffs.

## Done

- Bucket limits above 2^21 elements, sparse counting for few distinct values,
  counting up to a range of `n` when the data is evenly spread.
- Recognition of ordered input from the sample: rising and falling stretches,
  sorted runs, organ-pipe shapes.
- Radix route for wide data with no order or repetition.
- Radix and bucket passes that pick their loop from how often neighbours
  share a bucket; a check on the real bucket sizes after counting; reversal
  of descending input and descending buckets.
- Dense-bulk split: count a narrow band and sort only what lies outside it.
- Stronger baselines: `std::sort`, pdqsort, ska_sort and two radix sorts.

## Tried and not adopted

- Software write combining: no gain on this machine.
- A budgeted insertion pass for nearly sorted input.
- Shared scratch space across recursive calls.
- Rank prediction (bucket boundaries from the sample's distribution): 12–20%
  faster on skewed data, 15% slower on uniform data.
- Leaving the radix route when digit counts are nearly equal.
- Counting sort for nearly sorted data with a range under 2n.
- Reading the four quarters of the array in step on every input.
- Sending all data that is sorted in the large to the radix route.
