# Roadmap

The [latest comparison](README.md#repeated-keys-and-histogram-output) uses the merged header at `0053735` as its baseline. [Set 10](README.md#sparse-counting-with-outliers) used `77f7d5d`. [Set 9](README.md#recursive-bucket-workspace) used `150616d`. [Set 8](README.md#set-8-and-radix-partitioning) used `50f6fcd`. Earlier results against `3a1e209` are still in the [README](README.md#native-x86-64-results). Some open items retain the numbers that motivated them.

## Set 11 cycle

- [x] Merge the bucket workspace and sparse counting changes at `0053735`. Reserve 12 new inputs in `53119b5` before using set 10 for development.
- [x] Compare independent counters with grouped updates on ARM64. Sort bounded run records on wide plateaus, group equal keys in dense and sparse counts, and reverse descending sequences that start with equal keys.
- [x] Reduce unpredictable branches when expanding short histogram bins. Asymmetric tails at 100,000 measured 1.45× on ARM64 in both comparisons with the merge. The compressed input with 16 fixed low bits measured 2.32× and 2.31×.
- [x] Test all four integer types across run capacity, early rejection, failed allocations, shared low bits and partial final writes.
- [x] Time set 11 once on each platform. The geometric means at 5M were 1.43× on ARM64 and 1.29× on AMD. See the [timings, memory costs and regressions](README.md#repeated-keys-and-histogram-output).
- [ ] Investigate alternating blocks at 100,000 and periodic returns at 5M. Collect per-function profiles for the same decisions and compare generated loops with `0053735`.
- [ ] Repeat the AMD results for random plateaus, swapped neighbours at 1M and the 10% sorted prefix at 5M. Recheck the new routes on Intel.
- [ ] Recheck counting for nearly sorted ranges under 2n with the new histogram output loop.
- [ ] Prepare set 12 before using set 11 for tuning.

## Set 10 cycle

- [x] Reserve 12 new inputs in `d2ff249` before tuning on the previous 122.
- [x] Sweep distinct key limits. Scale the limit from 256 to 512 and enable recovery from 16,384 elements. At 10,000 elements, sorting a half-size suffix measured 0.60× in an ARM64 trial.
- [x] Reuse counted prefixes and separate scattered outliers. Check the exception limit, the merge boundary, duplicate keys in the suffix and failed allocations across all four types.
- [x] Time set 10 once per platform after tuning. At 5M the 12 inputs averaged 1.38× on ARM64 and 1.50× on Intel against `77f7d5d`. See the [sparse counting comparison](README.md#sparse-counting-with-outliers).
- [x] Investigate 10,000-key random plateaus and compare counter lanes with grouped updates.
- [ ] Revisit 10,000-key scattered outliers, where the expanded sparse table can cost an extra scan before giving up.
- [ ] Check the remaining losses against `150616d` on ARM64. At 5M, 997 staircases measured 0.85× and 0.86×, and 13 shard sequences measured 0.88× and 0.90×.
- [ ] Repeat the Intel regressions on “up, then down from top” (0.75–0.81×), powers of two and 100 distinct wide keys. Check compiler sensitivity on paths whose decisions stayed the same.
- [x] Prepare set 11 before using set 10 for tuning.

## Set 9 cycle

- [x] Reserve 12 new inputs in `10ecee1` before using set 8 for tuning. Record allocation counts, counter reuse and direct use of known ranges.
- [x] Alternate the buffers used for recursive distribution, reuse counters across siblings and avoid the full copy when children finish in the original array.
- [x] Use bucket bounds directly for dense children. Test growth, multiple active levels, failed allocations and gaps between completed slices across all four types.
- [x] Compare wide and narrow buckets for interleaved streams. Limit the wider counter table to cases with both local order and even spread.
- [x] Time set 9 after tuning. Geometric means ranged from 1.01× to 1.04× on ARM64 and 1.01× to 1.05× on Intel. [See timings and memory costs](README.md#recursive-bucket-workspace).
- [ ] Investigate alternating blocks at 100,000 on ARM64 (0.80× and 0.85×) and 13 shard sequences at 5M on Intel (0.87×). Recheck the memory tradeoff of the 5M riffle on AMD.
- [x] Prepare set 10 before tuning on set 9.
- [x] Recheck asymmetric tails at 100,000 against `150616d`. The original 0.75× on ARM64 was followed by 0.79× and 0.80× in set 10. The set 11 output loop reached 1.35× and 1.42× against the same reference.

## Set 8 cycle

- [x] Reserve 12 new inputs before changing dispatch. Compare the two headers as separate C translation units in rotating order.
- [x] Sweep 8–11 bit digits and combinations of high-bit partitioning and local radix passes on ARM64 and x86-64. The x86-64 wide route now shares one scratch allocation across all 512 partitions and uses the known high bits to bound the remaining passes.
- [x] Protect fixed-stride permutations and periodic waves when classifying short ordered batches. Check both streams when an even sampling stride might hide a random stream.
- [x] Reuse an ascending prefix when a small input ends with a short unsorted tail. Reverse a disjoint falling suffix in place.
- [x] Recheck the new routes against `qsort` for success and allocation failure. Include empty partitions and skipped digits that change the final buffer.
- [x] Time set 8 once after tuning. Its geometric means were 0.99–1.01× on ARM64 and 0.99–1.02× on AMD against `50f6fcd`.
- [x] Prepare set 9 before using set 8 for tuning.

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

- [ ] **Set 7.** Mixed-direction batches and expanding ranges improved on ARM64. Alternating blocks and jitter with swaps still need work. Check tagged pages at 100,000, where repeated timings varied even when the route stayed the same.
- [x] **Large wide keys on AMD.** Compared 8–11 bit digits with partitioning on an EPYC 9V74. A second 1M signed run against `3a1e209` gave 0.87× on set 4, after 0.78× on the earlier EPYC. The final comparison with `50f6fcd` on an EPYC 9V45 showed 1.82×, 2.08× and 1.98× at 5M for uniform 44-, 55- and 64-bit inputs. See the [sweep and follow-up comparisons](README.md#set-8-and-radix-partitioning).
- [ ] **AMD regressions on small and sparse inputs.** Repeat the 0.78× result for random plateaus at 10,000, 0.80× for reversed blocks at 100,000 and 0.86–0.87× for powers of two and 100 distinct wide values at 1M. Check code layout and compiler sensitivity before changing dispatch.
- [ ] **Partition threshold.** Measure around 2²² keys and on more CPUs. Include clustered, partially ordered and skewed 64-bit inputs. Compare against partitioning at widths already using 9 or 10 bits, especially 45 and 56 bits. Check the effect of working-set size before considering CPU detection.
- [x] **Full-width keys near the six-pass threshold.** Checked seven seeds at and around 1,048,576 on ARM64. At that size the median speedup against `3a1e209` was 0.93× on ARM64 and 1.26× on AMD. A higher threshold could hurt AMD.
- [x] **Many narrow clusters.** Sawtooth now takes radix even when each short cycle is rising. Fixed strides still use buckets.
- [ ] **Heavy tails and skew.** The new cluster cutoff helped Cauchy tails at 100,000 and two far bands at 1M. At 100,000, two tight clusters now take radix and improved 2.11× on ARM64 against `150616d`. Check more sizes near 65,536 and 2²⁰ keys.
- [x] **Random walk at 1M.** Limiting large counting tables to n slots avoided scanning 1.67M counters.
- [x] **Behind pdqsort at 10,000 elements.** The short-tail merge and suffix reversal both pulled ahead on the two known cases.
- [ ] **Interleaving and drift.** Riffle of two halves at 5M improved with a larger counter table. Investigate drifting walk at 5M and whether a smaller table preserves the riffle gains. Alternating sorted/random at 100,000 and the 60% band at 1M improved.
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

- [x] The tuning inputs and eleven additional sets are in `experiments/baselines.cpp`. Select them with `--set` and compare an earlier header with `make compare REF=<revision>`.
- [x] The randomized comparison against `qsort` is `make fuzz`.
- [x] CI runs `make fuzz`, builds the baselines program and checks every
  sort's output on all shape sets at 20,000 elements.
- [x] Retire the misleading `current` label in `experiments/variant_bench.c`. The library is `header` and the historical bucket-only variant is `bucket`.
- [x] The baselines program sorts several copies of a small array in a row,
  so sizes below 100,000 can be timed.
- [x] Prepare an eighth independent set before addressing the set 7 results.
- [ ] Small arrays shift by 5% to 20% with unrelated code changes ("two
  rising, interleaved" below 4,096 elements got 10% to 20% slower when the
  dense-bulk function was merely added to the file). Find out whether it is
  code layout, and whether it shows on another compiler.

## 3. Optimization ideas

These come from two external reviews of the code. The second review read the
version before the radix route existed, so each item says where it stands now.
Listed in the order they will be tried.

- [x] **Bit-range compression.** Check the sample first. Scan the full array for differing bits only when compression could enable counting.
- [x] **Keep the work when the sparse sort gives up.** Sort and merge the suffix after a long counted prefix. Gather scattered exceptions in bounded storage when a sample predicts few misses. See the [timings and peak memory](README.md#sparse-counting-with-outliers).
- [x] **Alternate buffers in recursive bucket distribution.** Children borrow the original slice and return the location of their result. See the [allocation measurements](README.md#allocations-at-5m-signed-keys).
- [x] **Use known ranges for dense buckets.** Skip the scan and sample when the bucket has at least 256 elements, its endpoints differ and its range fits a histogram of at most one slot per element.
- [ ] **Reduce the remaining copies and allocations.** Measure how often deeper calls copy a completed slice and when it is worth borrowing scratch for the other routes. Sparse children still benefit from finding their true range.
- [ ] **Sweep the bucket-route constants**: buckets at the top level,
  elements per bucket, the insertion threshold, and the 2^21-element switch.
  The switch is abrupt (about two million buckets just below it, about 512
  just above) and counts elements, so 64-bit arrays switch at twice the
  memory. Try a rule based on bytes of working set.
- [x] **Independent counter lanes**: done for the radix route (two sets of
  counters) and, as loops chosen per pass, for the bucket route.
- [x] **Reduce dependent updates in dense and sparse counting.** Count equal runs once when at least 48 of the 64 sampled pairs match. The [set 11 comparison](README.md#repeated-keys-and-histogram-output) covers the alternative counter layouts.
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

- [x] Under 15 ms, level with a radix sort. The set 8 ARM64 run measured 11.89 ms. The set 9 cycle measured 12.15 ms and 16.82 ms with little change against the paired reference.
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
- Shared scratch alone across general recursive calls. The new high-bit partition also eliminates range discovery in each child.
- Rank prediction (bucket boundaries from the sample's distribution): 12–20%
  faster on skewed data, 15% slower on uniform data.
- Leaving the radix route when digit counts are nearly equal.
- Counting sort for nearly sorted data with a range under 2n.
- Reading the four quarters of the array in step on every input.
- Sending all data that is sorted in the large to the radix route.
