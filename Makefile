# Compiler settings
CC = gcc
CFLAGS = -Wall -Wextra -O3 -march=native -mtune=native

# Source files
SRCS = benchmark.c
OBJS = $(SRCS:.c=.o)
TARGET = ahb_sort

# Debug build settings
DEBUG_DIR = debug
DEBUG_TARGET = $(DEBUG_DIR)/$(TARGET)
DEBUG_CFLAGS = -g -DDEBUG

# Release build settings
RELEASE_DIR = release
RELEASE_TARGET = $(RELEASE_DIR)/$(TARGET)

# Default target
all: release

# Debug build
debug: CFLAGS += $(DEBUG_CFLAGS)
debug: $(DEBUG_TARGET)

$(DEBUG_TARGET): $(SRCS) ahb_sort.h
	@mkdir -p $(DEBUG_DIR)
	$(CC) $(CFLAGS) $(SRCS) -o $@ -lm

# Release build
release: $(RELEASE_TARGET)

$(RELEASE_TARGET): $(SRCS) ahb_sort.h
	@mkdir -p $(RELEASE_DIR)
	$(CC) $(CFLAGS) $(SRCS) -o $@ -lm

# Clean build files
clean:
	rm -rf $(DEBUG_DIR) $(RELEASE_DIR) $(OBJS)

# Run benchmarks
benchmark: release
	./$(RELEASE_TARGET)

# Correctness tests, built with sanitizers
TEST_TARGET = $(DEBUG_DIR)/test_ahb_sort
TEST_CFLAGS = -Wall -Wextra -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=undefined

$(TEST_TARGET): test_ahb_sort.c ahb_sort.h
	@mkdir -p $(DEBUG_DIR)
	$(CC) $(TEST_CFLAGS) $< -o $@ -lm

test: $(TEST_TARGET)
	./$(TEST_TARGET)

# Timing comparison of experimental variants (see experiments/)
VARIANT_TARGET = $(RELEASE_DIR)/variant_bench

$(VARIANT_TARGET): experiments/variant_bench.c experiments/ahb_variant.inc ahb_sort.h
	@mkdir -p $(RELEASE_DIR)
	$(CC) $(CFLAGS) $< -o $@ -lm

variants: $(VARIANT_TARGET)
	./$(VARIANT_TARGET)

# Randomized comparison against qsort, built with sanitizers
FUZZ_TARGET = $(DEBUG_DIR)/fuzz

$(FUZZ_TARGET): experiments/fuzz.c ahb_sort.h
	@mkdir -p $(DEBUG_DIR)
	$(CC) $(TEST_CFLAGS) $< -o $@ -lm

fuzz: $(FUZZ_TARGET)
	./$(FUZZ_TARGET)

# Comparison against stronger baselines: std::sort, pdqsort, ska_sort and two
# radix sorts. pdqsort.h and ska_sort.hpp are downloaded on first use and are
# not part of this repository.
CXX ?= c++
BASELINES_TARGET = $(RELEASE_DIR)/baselines
THIRD_PARTY = experiments/third_party
# The two -Wno flags silence warnings from inside ska_sort.hpp
BASELINES_CXXFLAGS = -std=c++17 -Wall -Wextra -Wno-deprecated-declarations -Wno-implicit-fallthrough -O3 -march=native -mtune=native

$(THIRD_PARTY)/pdqsort.h:
	@mkdir -p $(THIRD_PARTY)
	curl -sfL -o $@ https://raw.githubusercontent.com/orlp/pdqsort/master/pdqsort.h

$(THIRD_PARTY)/ska_sort.hpp:
	@mkdir -p $(THIRD_PARTY)
	curl -sfL -o $@ https://raw.githubusercontent.com/skarupke/ska_sort/master/ska_sort.hpp

$(BASELINES_TARGET): experiments/baselines.cpp ahb_sort.h $(THIRD_PARTY)/pdqsort.h $(THIRD_PARTY)/ska_sort.hpp
	@mkdir -p $(RELEASE_DIR)
	$(CXX) $(BASELINES_CXXFLAGS) $< -o $@

baselines: $(BASELINES_TARGET)
	./$(BASELINES_TARGET)

# The same comparison with an earlier version of the header added as
# "previous": make compare REF=<git revision> [ARGS="--set set4 5000000"]
REF ?= origin/main
COMPARE_TARGET = $(RELEASE_DIR)/baselines_compare
PREVIOUS_DIR = $(RELEASE_DIR)/previous

compare: $(THIRD_PARTY)/pdqsort.h $(THIRD_PARTY)/ska_sort.hpp
	@mkdir -p $(PREVIOUS_DIR)
	git show $(REF):ahb_sort.h > $(PREVIOUS_DIR)/ahb_sort.h
	printf '#include "ahb_sort.h"\nvoid ahb_previous(int *a, int n) { AHB_Sort(a, n); }\n' > $(PREVIOUS_DIR)/previous.c
	$(CC) $(CFLAGS) -c $(PREVIOUS_DIR)/previous.c -o $(PREVIOUS_DIR)/previous.o
	$(CXX) $(BASELINES_CXXFLAGS) -DAHB_PREVIOUS experiments/baselines.cpp $(PREVIOUS_DIR)/previous.o -o $(COMPARE_TARGET)
	./$(COMPARE_TARGET) $(ARGS)

# Run debug version
run_debug: debug
	./$(DEBUG_TARGET)

# Run release version
run: release
	./$(RELEASE_TARGET)

.PHONY: all debug release clean benchmark test variants fuzz baselines compare run_debug run
