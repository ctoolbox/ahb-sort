// Compare AHB with two candidate routes on wide unsigned keys.
// Each route discovers the range, allocates its own scratch and is checked
// against std::sort. Run with make wide [ARGS="1000000 5000000"].
#include <algorithm>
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

static void measure(size_t n, unsigned bits, bool skew) {
    std::vector<Key> input(n), work(n);
    Key state = 88172645463325252ULL;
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

int main(int argc, char **argv) {
    std::printf("       n bits shape      AHB ms    LSD ms    MSD ms");
#ifdef AHB_PREVIOUS
    std::printf("    old ms");
#endif
    std::puts("");
    for (int i = 1; i < argc || i == 1; ++i) {
        char *end = nullptr;
        unsigned long n = argc == 1 ? 1000000 : std::strtoul(argv[i], &end, 10);
        if ((end && *end) || !n || n > UINT32_MAX) return 2;
        for (unsigned bits : {34u, 44u, 45u, 55u, 56u, 64u}) measure(n, bits, false);
        measure(n, 64, true);
    }
}
