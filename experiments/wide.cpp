// Compare AHB with two candidate routes on wide unsigned keys.
// Each route discovers the range, allocates its own scratch and is checked
// against std::sort. Run with make wide [ARGS="--seeds 7 1000000 5000000"].
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "../ahb_sort.h"

using Key = uint64_t;
using Sort = void (*)(Key *, size_t);
using Clock = std::chrono::steady_clock;

#ifdef AHB_PREVIOUS
extern "C" void ahb_current64(Key *, size_t);
extern "C" void ahb_previous64(Key *, size_t);
#endif

static unsigned width(Key *a, size_t n, Key &low) {
    Key high = low = a[0];
    for (size_t i = 1; i < n; ++i) {
        low = std::min(low, a[i]);
        high = std::max(high, a[i]);
    }
    unsigned bits = 1;
    while (bits < 64 && ((high - low) >> bits)) ++bits;
    return bits;
}

// Equal-width digits of up to 11 bits. Count all passes together.
template<unsigned Passes>
static void lsd(Key *a, size_t n, Key low, unsigned bits) {
    const unsigned digit = (bits + Passes - 1) / Passes;
    const unsigned size = 1u << digit, mask = size - 1;
    uint32_t hist[Passes][2048] = {};
    Key *scratch = new Key[n];
    for (size_t i = 0; i < n; ++i) {
        Key x = a[i] - low;
        for (unsigned p = 0; p < Passes; ++p) {
            ++hist[p][x & mask];
            x >>= digit;
        }
    }
    Key *source = a, *target = scratch;
    for (unsigned p = 0; p < Passes; ++p) {
        if (hist[p][0] == n) continue;
        uint32_t sum = 0;
        for (unsigned b = 0; b < size; ++b) {
            uint32_t count = hist[p][b];
            hist[p][b] = sum;
            sum += count;
        }
        for (size_t i = 0; i < n; ++i) {
            Key x = source[i];
            target[hist[p][((x - low) >> (p * digit)) & mask]++] = x;
        }
        std::swap(source, target);
    }
    if (source != a) std::memcpy(a, source, n * sizeof(Key));
    delete[] scratch;
}

static void wide_lsd(Key *a, size_t n) {
    Key low;
    unsigned bits = width(a, n, low);
    if (bits <= 44) lsd<4>(a, n, low, bits);
    else if (bits <= 55) lsd<5>(a, n, low, bits);
    else lsd<6>(a, n, low, bits);
}

// Partition once by high bits, then let AHB handle the narrower subarrays.
static void msd(Key *a, size_t n) {
    Key low;
    unsigned bits = width(a, n, low);
    unsigned shift = bits > 11 ? bits - 11 : 0;
    uint32_t end[2048] = {};
    Key *scratch = new Key[n];
    for (size_t i = 0; i < n; ++i) ++end[(a[i] - low) >> shift];
    uint32_t sum = 0;
    for (auto &pos : end) {
        uint32_t count = pos;
        pos = sum;
        sum += count;
    }
    for (size_t i = 0; i < n; ++i) scratch[end[(a[i] - low) >> shift]++] = a[i];
    uint32_t start = 0;
    for (uint32_t stop : end) {
        if (stop - start > 1) ahb_sort_u64(scratch + start, stop - start);
        start = stop;
    }
    std::memcpy(a, scratch, n * sizeof(Key));
    delete[] scratch;
}

// Sweep fixed digit widths, optionally partitioning by the top High bits.
// After partitioning, each slice can use the original array as its other
// buffer. The high bits are known, so only the remaining digits need work.
template<unsigned Digit, unsigned High = 0>
static void candidate(Key *a, size_t n) {
    Key low;
    unsigned bits = width(a, n, low);
    constexpr unsigned size = 1u << Digit, mask = size - 1;
    const unsigned remaining = bits > High ? bits - High : 0;
    const unsigned passes = (remaining + Digit - 1) / Digit;
    Key *scratch = new Key[n];
    uint32_t end[1u << High] = {};
    if constexpr (High) {
        for (size_t i = 0; i < n; ++i) ++end[(a[i] - low) >> remaining];
        uint32_t sum = 0;
        for (auto &pos : end) {
            uint32_t count = pos;
            pos = sum;
            sum += count;
        }
        for (size_t i = 0; i < n; ++i) scratch[end[(a[i] - low) >> remaining]++] = a[i];
    } else {
        end[0] = (uint32_t)n;
    }
    uint32_t hist[(64 + Digit - 1) / Digit][size];
    size_t start = 0;
    for (size_t stop : end) {
        if (start == stop) continue;
        Key *source = (High ? scratch : a) + start;
        Key *target = (High ? a : scratch) + start;
        size_t length = stop - start;
        std::memset(hist, 0, passes * sizeof(hist[0]));
        for (size_t i = 0; i < length; ++i) {
            Key x = source[i] - low;
            for (unsigned p = 0; p < passes; ++p) {
                ++hist[p][x & mask];
                x >>= Digit;
            }
        }
        for (unsigned p = 0; p < passes; ++p) {
            unsigned shift = p * Digit;
            if (hist[p][((source[0] - low) >> shift) & mask] == length) continue;
            uint32_t sum = 0;
            for (auto &pos : hist[p]) {
                uint32_t count = pos;
                pos = sum;
                sum += count;
            }
            for (size_t i = 0; i < length; ++i) {
                Key x = source[i];
                target[hist[p][((x - low) >> shift) & mask]++] = x;
            }
            std::swap(source, target);
        }
        if (source != a + start) std::memcpy(a + start, source, length * sizeof(Key));
        start = stop;
    }
    delete[] scratch;
}

template<size_t count>
static void measure(size_t n, unsigned bits, bool skew, unsigned seed, const Sort (&sorts)[count],
                    unsigned rounds) {
    std::vector<Key> input(n), work(n);
    Key state = 88172645463325252ULL + seed;
    for (Key &x : input) {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        x = state >> (64 - bits);
        if (skew) x >>= state % 24;
    }
    auto expected = input;
    std::sort(expected.begin(), expected.end());
    double best[count];
    for (double &ms : best) ms = 1e30;
    for (unsigned round = 0; round < rounds; ++round) {
        for (unsigned j = 0; j < count; ++j) {
            unsigned s = (round + j) % count;
            work = input;
            auto start = Clock::now();
            sorts[s](work.data(), n);
            double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
            if (work != expected) {
                std::fprintf(stderr, "wrong output: sort %u, %u bits, n=%zu\n", s, bits, n);
                std::exit(1);
            }
            best[s] = std::min(best[s], ms);
        }
    }
    std::printf("%8zu %2u %-7s", n, bits, skew ? "skew" : "uniform");
    for (double ms : best) std::printf(" %9.3f", ms);
    std::puts("");
    std::fflush(stdout);
}

static uint32_t positive(const char *arg) {
    uint32_t value = 0;
    const char *end = arg + std::strlen(arg);
    auto result = std::from_chars(arg, end, value);
    if (result.ec != std::errc{} || result.ptr != end || !value) {
        std::fprintf(stderr, "usage: wide [--sweep] [--seeds count] [size ...] (positive 32-bit integers)\n");
        std::exit(2);
    }
    return value;
}

int main(int argc, char **argv) {
    int first = 1;
    unsigned seeds = 1;
    bool sweep = first < argc && !std::strcmp(argv[first], "--sweep");
    if (sweep) ++first;
    if (first + 1 < argc && !std::strcmp(argv[first], "--seeds")) {
        seeds = positive(argv[first + 1]);
        first += 2;
    }
    std::vector<size_t> sizes;
    for (int i = first; i < argc; ++i) sizes.push_back(positive(argv[i]));
    if (sizes.empty()) sizes.push_back(1000000);
    const Sort sorts[] = {
#ifdef AHB_PREVIOUS
        ahb_current64, wide_lsd, msd, ahb_previous64,
#else
        ahb_sort_u64, wide_lsd, msd,
#endif
    };
    const Sort variants[] = {
        ahb_sort_u64, candidate<8>, candidate<9>, candidate<10>, candidate<11>,
        candidate<9, 6>, candidate<9, 9>, candidate<10, 6>, candidate<10, 9>
    };
    if (sweep) {
        std::puts("       n bits shape      AHB ms      LSD8      LSD9     LSD10     LSD11       6+9       9+9      6+10      9+10");
    } else {
        std::printf("       n bits shape      AHB ms    LSD ms    MSD ms");
#ifdef AHB_PREVIOUS
        std::printf("    old ms");
#endif
        std::puts("");
    }
    for (size_t n : sizes) {
        for (unsigned seed = 0; seed < seeds; ++seed) {
            if (seeds > 1) std::printf("seed offset %u\n", seed);
            if (sweep) {
                for (unsigned bits : {44u, 55u, 64u}) measure(n, bits, false, seed, variants, 5);
                measure(n, 64, true, seed, variants, 5);
            } else {
                constexpr unsigned rounds = 2 * sizeof(sorts) / sizeof(*sorts);
                for (unsigned bits : {34u, 44u, 45u, 55u, 56u, 64u})
                    measure(n, bits, false, seed, sorts, rounds);
                measure(n, 64, true, seed, sorts, rounds);
            }
        }
    }
}
