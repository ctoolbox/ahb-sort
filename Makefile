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

$(RELEASE_DIR)/wide: experiments/wide.cpp ahb_sort.h
	@mkdir -p $(RELEASE_DIR)
	$(CXX) $(CFLAGS) -std=c++17 $< -o $@

wide: $(RELEASE_DIR)/wide
	./$(RELEASE_DIR)/wide $(ARGS)

variants: $(VARIANT_TARGET)
	./$(VARIANT_TARGET)

# Randomized comparison against qsort, built with sanitizers
FUZZ_TARGET = $(DEBUG_DIR)/fuzz

$(FUZZ_TARGET): experiments/fuzz.c ahb_sort.h
	@mkdir -p $(DEBUG_DIR)
	$(CC) $(TEST_CFLAGS) $< -o $@ -lm

fuzz: $(FUZZ_TARGET)
	./$(FUZZ_TARGET) 32 1
	./$(FUZZ_TARGET) 32 17
	./$(FUZZ_TARGET) 32 100
	./$(FUZZ_TARGET)

# Comparison against stronger baselines: std::sort, pdqsort, ska_sort and two
# radix sorts. pdqsort.h and ska_sort.hpp are downloaded on first use and are
# not part of this repository.
CXX ?= c++
BASELINES_TARGET = $(RELEASE_DIR)/baselines
THIRD_PARTY = experiments/third_party
# The two -Wno flags silence warnings from inside ska_sort.hpp
BASELINES_CXXFLAGS = -std=c++17 -Wall -Wextra -Wno-deprecated-declarations -Wno-implicit-fallthrough -O3 -march=native -mtune=native

# Pin the bytes accepted from upstream, including previously cached files.
BASELINE_HEADERS = $(THIRD_PARTY)/pdqsort.h $(THIRD_PARTY)/ska_sort.hpp
PDQ_SHA = 1916aff237fc7ecc638dec6397662334552a1b6f823fa65011a8dfe831237fc0
SKA_SHA = 440456435f9052998bd48fbc501870ce3975bcff400b906783768694f37264ca
verify-headers: $(BASELINE_HEADERS)
	@printf '%s  %s\n' $(PDQ_SHA) $(THIRD_PARTY)/pdqsort.h $(SKA_SHA) $(THIRD_PARTY)/ska_sort.hpp | shasum -a 256 -c -

$(THIRD_PARTY)/pdqsort.h:
	@mkdir -p $(THIRD_PARTY)
	curl -sfL -o $@.tmp https://raw.githubusercontent.com/orlp/pdqsort/master/pdqsort.h
	@echo "$(PDQ_SHA)  $@.tmp" | shasum -a 256 -c -
	mv $@.tmp $@

$(THIRD_PARTY)/ska_sort.hpp:
	@mkdir -p $(THIRD_PARTY)
	curl -sfL -o $@.tmp https://raw.githubusercontent.com/skarupke/ska_sort/master/ska_sort.hpp
	@echo "$(SKA_SHA)  $@.tmp" | shasum -a 256 -c -
	mv $@.tmp $@

$(BASELINES_TARGET): experiments/baselines.cpp ahb_sort.h $(BASELINE_HEADERS) | verify-headers
	@mkdir -p $(RELEASE_DIR)
	$(CXX) $(BASELINES_CXXFLAGS) $< -o $@

$(DEBUG_DIR)/trace: experiments/baselines.cpp ahb_sort.h $(BASELINE_HEADERS) | verify-headers
	@mkdir -p $(DEBUG_DIR)
	$(CXX) $(BASELINES_CXXFLAGS) -DAHB_REPORT $< -o $@

$(DEBUG_DIR)/check_baselines: experiments/baselines.cpp ahb_sort.h $(BASELINE_HEADERS) | verify-headers
	@mkdir -p $(DEBUG_DIR)
	$(CXX) $(BASELINES_CXXFLAGS) $(TEST_CFLAGS) $< -o $@

check-baselines: $(DEBUG_DIR)/check_baselines
	./$(DEBUG_DIR)/check_baselines --check --set all 20000

trace: $(DEBUG_DIR)/trace
	./$(DEBUG_DIR)/trace $(ARGS)

baselines: $(BASELINES_TARGET)
	./$(BASELINES_TARGET)

# The same comparison with an earlier version of the header added as
# "previous": make compare REF=<git revision> [ARGS="--set set4 5000000"]
REF ?= origin/main
COMPARE_TARGET = $(RELEASE_DIR)/baselines_compare
PREVIOUS_DIR = $(RELEASE_DIR)/previous

previous-header:
	@mkdir -p $(PREVIOUS_DIR)
	git show $(REF):ahb_sort.h > $(PREVIOUS_DIR)/ahb_sort.h

# Compile the two headers in identical C translation units so compiler
# language and inlining into the C++ driver do not bias the comparison.
COMPARE_OBJECTS = $(PREVIOUS_DIR)/old.o $(PREVIOUS_DIR)/new.o
compare-objects: previous-header
	printf '#include <ahb_sort.h>\nvoid SORT32(int *a, int n) { AHB_Sort(a, n); }\nvoid SORT64(uint64_t *a, size_t n) { ahb_sort_u64(a, n); }\n' > $(PREVIOUS_DIR)/wrapper.c
	$(CC) $(CFLAGS) -I$(PREVIOUS_DIR) -DSORT32=ahb_previous -DSORT64=ahb_previous64 -c $(PREVIOUS_DIR)/wrapper.c -o $(PREVIOUS_DIR)/old.o
	$(CC) $(CFLAGS) -I. -DSORT32=ahb_current -DSORT64=ahb_current64 -c $(PREVIOUS_DIR)/wrapper.c -o $(PREVIOUS_DIR)/new.o

compare-wide: compare-objects
	$(CXX) $(CFLAGS) -std=c++17 -DAHB_PREVIOUS experiments/wide.cpp $(COMPARE_OBJECTS) -o $(RELEASE_DIR)/wide_compare
	./$(RELEASE_DIR)/wide_compare $(ARGS)

compare-pair: COMPARE_FLAGS = -DAHB_PAIRED
compare compare-pair: verify-headers compare-objects
	$(CXX) $(BASELINES_CXXFLAGS) -DAHB_PREVIOUS $(COMPARE_FLAGS) experiments/baselines.cpp $(COMPARE_OBJECTS) -o $(COMPARE_TARGET)
	./$(COMPARE_TARGET) $(ARGS)

# Run debug version
run_debug: debug
	./$(DEBUG_TARGET)

# Run release version
run: release
	./$(RELEASE_TARGET)

.PHONY: all debug release clean benchmark test variants wide fuzz trace verify-headers check-baselines baselines previous-header compare-objects compare-wide compare-pair compare run_debug run
