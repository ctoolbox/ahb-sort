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

static void measure(size_t n, unsigned bits, bool skew, unsigned seed) {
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
    const Sort sorts[] = {
        ahb_sort_u64, wide_lsd, msd,
#ifdef AHB_PREVIOUS
        ahb_previous64,
#endif
    };
    constexpr unsigned count = sizeof(sorts) / sizeof(*sorts);
    double best[count];
    for (double &ms : best) ms = 1e30;
    for (unsigned round = 0; round < 2 * count; ++round) {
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
        std::fprintf(stderr, "usage: wide [--seeds count] [size ...] (positive 32-bit integers)\n");
        std::exit(2);
    }
    return value;
}

int main(int argc, char **argv) {
    int first = 1;
    unsigned seeds = 1;
    if (argc > 2 && !std::strcmp(argv[1], "--seeds")) {
        seeds = positive(argv[2]);
        first = 3;
    }
    std::vector<size_t> sizes;
    for (int i = first; i < argc; ++i) sizes.push_back(positive(argv[i]));
    if (sizes.empty()) sizes.push_back(1000000);
    std::printf("       n bits shape      AHB ms    LSD ms    MSD ms");
#ifdef AHB_PREVIOUS
    std::printf("    old ms");
#endif
    std::puts("");
    for (size_t n : sizes) {
        for (unsigned seed = 0; seed < seeds; ++seed) {
            if (seeds > 1) std::printf("seed offset %u\n", seed);
            for (unsigned bits : {34u, 44u, 45u, 55u, 56u, 64u}) measure(n, bits, false, seed);
            measure(n, 64, true, seed);
        }
    }
}
