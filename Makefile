CXX      := g++
CC       := gcc
MPICXX   := mpicxx
NVCC     := nvcc

CXXFLAGS := -O3 -std=c++17 -Wall -Wextra -march=native -ffast-math
CFLAGS   := -O3 -Wall -Wextra -march=native
NVCCFLAGS:= -O3 -std=c++17 -arch=sm_86 -Xcompiler "-Wall"

BIN_DIR  := bin

TARGETS  := $(BIN_DIR)/stream_bench \
            $(BIN_DIR)/pipeline_seq \
            $(BIN_DIR)/pipeline_cpu_p13 \
            $(BIN_DIR)/pipeline_mpi_p14 \
            $(BIN_DIR)/pipeline_gpu_p15 \
            $(BIN_DIR)/pipeline_opencv \
            $(BIN_DIR)/gpu_info

.PHONY: all clean dirs

all: dirs $(TARGETS)

dirs:
	@mkdir -p $(BIN_DIR) data results/raw results/plots report

$(BIN_DIR)/stream_bench: src/stream_bench.c
	$(CC) $(CFLAGS) -fopenmp $< -o $@

$(BIN_DIR)/pipeline_seq: src/pipeline_seq.cpp src/common.h
	$(CXX) $(CXXFLAGS) -fno-tree-vectorize $< -o $@ -lm

$(BIN_DIR)/pipeline_cpu_p13: src/pipeline_cpu_p13.cpp src/common.h
	$(CXX) $(CXXFLAGS) -fopenmp -mavx2 -mfma $< -o $@ -lm

$(BIN_DIR)/pipeline_mpi_p14: src/pipeline_mpi_p14.cpp src/common.h
	$(MPICXX) $(CXXFLAGS) -DOMPI_SKIP_MPICXX $< -o $@ -lm

$(BIN_DIR)/pipeline_gpu_p15: src/pipeline_gpu_p15.cu src/common.h
	$(NVCC) $(NVCCFLAGS) $< -o $@

$(BIN_DIR)/pipeline_opencv: src/pipeline_opencv.cpp src/common.h
	$(CXX) $(CXXFLAGS) $< -o $@ `pkg-config --cflags --libs opencv4`

$(BIN_DIR)/gpu_info: src/gpu_info.cu
	$(NVCC) $(NVCCFLAGS) $< -o $@

clean:
	rm -rf $(BIN_DIR)
