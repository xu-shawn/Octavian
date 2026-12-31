# Octavian. Targets:
#   make           the engines and the measuring tools (CPU; with Vulkan installed the (0, 0) gate runs on any graphics card)
#   make cuda      the engines, their checks and the fitting tools for an NVIDIA card (CUDA toolkit)
#   make check     everything against cubiomes and MC-Measure
#   make fit       the fitting tools that need no card (tools/fit)
#   make bench     timings of the card's kernels (tools/bench)
#   make spv       core/gpu/gate.spv again from gate.comp (glslc)
#   make data      core/worldgen_data.hpp and core/biome_names.hpp again from cubiomes
# The core needs x86-64 with AVX2. -ffp-contract=off is required: the noise must round exactly as Java (and cubiomes) do.
CC       ?= gcc
CXX      ?= g++
OPT      ?= -O3 -march=native -ffp-contract=off
CXXFLAGS := $(OPT) -std=c++20 -pthread -Icore -Wall -Wno-unused -Wno-misleading-indentation -Wno-maybe-uninitialized
CORE     := $(wildcard core/*.hpp core/gpu/*.hpp core/gpu/*.h)

GLSLC    ?= glslc
VULKAN   ?= $(shell pkg-config --exists vulkan 2>/dev/null && echo 1 || echo 0)
ifeq ($(VULKAN),1)
GPU_FLAGS := -DOCTAVIAN_VULKAN $(shell pkg-config --cflags vulkan)
GPU_LIBS  := $(shell pkg-config --libs vulkan)
GPU_BINS  := bin/gate.spv
endif

NVCC     ?= nvcc
CUDA     ?= /usr/local/cuda
ARCH     ?= -arch=native
CUDALIB  := -L$(CUDA)/lib64 -L$(CUDA)/lib -lcudart_static -ldl -lrt

.PHONY: all cuda synth fit bench spv data test check clean
all: bin/origin bin/anywhere bin/survey bin/measure bin/mcmeasure bin/validate bin/gatecheck $(GPU_BINS)

build bin:
	mkdir -p $@

# ---------------------------------------------------------------------------------------------- CPU (and Vulkan)

bin/origin: engines/origin.cpp $(CORE) | bin
	$(CXX) $(CXXFLAGS) $(GPU_FLAGS) $< $(GPU_LIBS) -o $@
bin/anywhere bin/survey: bin/%: engines/%.cpp $(CORE) | bin
	$(CXX) $(CXXFLAGS) $< -o $@
bin/measure bin/gatecheck: bin/%: tools/%.cpp $(CORE) | bin
	$(CXX) $(CXXFLAGS) $< -o $@
# (the gate's SPIR-V is committed, so that a build needs no glslc)
bin/gate.spv: core/gpu/gate.spv | bin
	cp $< $@
spv:
	$(GLSLC) --target-env=vulkan1.2 -O core/gpu/gate.comp -o core/gpu/gate.spv

# ------------------------------------------------------------------------------------- MC-Measure (git submodule)
# The record sheet's measuring tool and its copy of cubiomes: the reference for every check. The flags are its own.

MCM      := MC-Measure
MCFLAGS  := -O3 -ffp-contract=off -fwrapv -I$(MCM) -I$(MCM)/lib
MCLIB    := $(addprefix build/mcm_,biomenoise.o biomes.o generator.o layers.o noise.o terrainnoise.o)
MCHEAD   := $(wildcard $(MCM)/*.h $(MCM)/lib/*.h $(MCM)/lib/tables/*.h)
$(MCLIB): build/mcm_%.o: $(MCM)/lib/%.c $(MCHEAD) | build
	$(CC) $(MCFLAGS) -c $< -o $@
build/mcm_fast.o build/mcm_png.o: build/mcm_%.o: $(MCM)/%.c $(MCHEAD) | build
	$(CC) $(MCFLAGS) -c $< -o $@
build/mcm_tile.o: $(MCM)/tile.c $(MCHEAD) | build
	$(CC) $(MCFLAGS) -ffp-contract=fast -c $< -o $@
build/mcm_tile_avx2.o: $(MCM)/tile.c $(MCHEAD) | build
	$(CC) $(MCFLAGS) -ffp-contract=fast -mavx2 -mfma -mpopcnt -mbmi -DKERNEL=KERNEL_AVX2 -c $< -o $@
bin/mcmeasure: $(MCM)/measure.c $(addprefix build/mcm_,fast.o png.o tile.o tile_avx2.o) $(MCLIB) | bin
	$(CC) $(MCFLAGS) $^ -lm -pthread -o $@
bin/validate: tools/validate.cpp $(CORE) $(MCLIB) | bin
	$(CXX) $(CXXFLAGS) -I$(MCM)/lib $< $(MCLIB) -lm -o $@

# The biome tree, the spline tables and the biome names, from cubiomes.
data: build/export_constants
	build/export_constants > core/worldgen_data.hpp
	python3 tools/gen_biome_names.py > core/biome_names.hpp
build/export_constants: tools/export_constants.c $(MCLIB) | build
	$(CC) $(MCFLAGS) $< $(MCLIB) -lm -o $@

# ----------------------------------------------------------------------------------------- NVIDIA cards (CUDA)

CUDA_DEP := $(wildcard core/gpu/*.h core/gpu/*.cuh core/gpu/*.hpp) core/blurshape.hpp
CUDA_OBJ := $(addprefix build/cuda,gate.o cuts.o tables.o flood.o seq.o) build/cardbusy.o
CUDA_CXX := $(CXX) $(CXXFLAGS) -DOCTAVIAN_CUDA -I$(CUDA)/include
# (the cuts are heuristics: they need not round as the CPU does)
build/cudacuts.o:   KERNEL_FLAGS := -fmad=true -ftz=true -prec-div=false -prec-sqrt=false
build/cudatables.o: KERNEL_FLAGS := -fmad=false
build/cudaflood.o:  KERNEL_FLAGS := -fmad=false -maxrregcount=128
$(filter build/cuda%,$(CUDA_OBJ)): build/%.o: core/gpu/%.cu $(CUDA_DEP) | build
	$(NVCC) -O3 -std=c++17 $(KERNEL_FLAGS) $(NVFLAGS) $(ARCH) -c $< -o $@
build/cardbusy.o: core/gpu/cardbusy.cu core/gpu/cardbusy.h | build
	$(NVCC) -O3 -std=c++17 $(NVFLAGS) $(ARCH) -c $< -o $@

FIT_CPU  := $(addprefix bin/,cardsample_cpu originfeat gridfeat countfeat realworlds patchfit patchfeat synthfeat steps)
FIT_CUDA := $(addprefix bin/,seqplan jointplan gateplan worthfit)
BENCH    := $(addprefix bin/,cutbench floodbench exactbench scanbench seqbench softbench)

# (bin/origin and bin/anywhere are built anew each time: they take the place of the CPU's)
cuda: $(CUDA_OBJ) synth fit $(FIT_CUDA) bin/survey bin/measure bin/mcmeasure bin/validate bin/gatecheck | bin
	$(CUDA_CXX) engines/origin.cpp build/cudagate.o build/cudacuts.o build/cudaflood.o build/cardbusy.o $(CUDALIB) -o bin/origin
	$(CUDA_CXX) engines/anywhere.cpp build/cudagate.o build/cudatables.o build/cudaflood.o build/cudaseq.o build/cardbusy.o $(CUDALIB) -o bin/anywhere

# The same engines for synthetic worlds (synth=FILE, core/synth.hpp), and the sampler that makes them.
SYNTH_OBJ := $(addprefix build/synth_,gate.o cuts.o tables.o flood.o seq.o)
build/synth_flood.o: SYNTH_FLAGS := -maxrregcount=128
$(SYNTH_OBJ): build/synth_%.o: core/gpu/cuda%.cu $(CUDA_DEP) | build
	$(NVCC) -O3 -std=c++17 -fmad=false -DOCT_SYNTH $(SYNTH_FLAGS) $(NVFLAGS) $(ARCH) -c $< -o $@
synth: bin/origin_synth bin/anywhere_synth bin/cardsample
bin/origin_synth: engines/origin.cpp build/synth_gate.o build/synth_cuts.o build/synth_flood.o build/cardbusy.o $(CORE) | bin
	$(CUDA_CXX) -DOCT_SYNTH $< $(filter %.o,$^) $(CUDALIB) -o $@
bin/anywhere_synth: engines/anywhere.cpp build/synth_gate.o build/synth_tables.o build/synth_flood.o build/synth_seq.o build/cardbusy.o $(CORE) | bin
	$(CUDA_CXX) -DOCT_SYNTH $< $(filter %.o,$^) $(CUDALIB) -o $@
bin/cardsample: tools/fit/cardsample.cpp build/synth_flood.o build/cardbusy.o $(CORE) | bin
	$(CUDA_CXX) -DOCT_SYNTH $< $(filter %.o,$^) $(CUDALIB) -o $@

# ------------------------------------------------------------------------------------------ fitting and timing

fit: $(FIT_CPU)
bin/cardsample_cpu: tools/fit/cardsample.cpp tools/fit/cpucard/cpucard.cpp tools/fit/synthflood.hpp $(CORE) | bin
	$(CXX) $(CXXFLAGS) -Itools/fit/cpucard $(filter %.cpp,$^) -o $@
$(filter-out bin/cardsample_cpu,$(FIT_CPU)): bin/%: tools/fit/%.cpp $(CORE) | bin
	$(CXX) $(CXXFLAGS) $< -o $@
$(FIT_CUDA): bin/%: tools/fit/%.cpp $(CUDA_OBJ) $(CORE) | bin
	$(CUDA_CXX) $< $(CUDA_OBJ) $(CUDALIB) -o $@
$(BENCH): bin/%: tools/bench/%.cpp $(CUDA_OBJ) $(CORE) | bin
	$(CUDA_CXX) $< $(CUDA_OBJ) $(CUDALIB) -o $@
bin/tabbench: tools/bench/tabbench.cu core/gpu/cudatables.cu $(CUDA_DEP) build/cardbusy.o | bin
	$(NVCC) -O3 -std=c++17 -fmad=false $(ARCH) $< build/cardbusy.o -o $@
bin/permbench: tools/bench/permbench.cu core/gpu/fastperm.cuh | bin
	$(NVCC) -O3 -std=c++17 -fmad=false $(ARCH) $< -o $@
bench: $(BENCH) bin/tabbench bin/permbench

# ---------------------------------------------------------------------------------------------------- checks

test:
	python3 -m pytest -q tests

check: all test
	bin/validate 100 200
	bin/gatecheck 1000000
	python3 tools/check_measure.py 40
	python3 tools/check_engines.py

clean:
	rm -rf bin build
