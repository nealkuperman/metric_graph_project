CC      = cc
CFLAGS  = -std=c11 -Wall -Wextra
LDLIBS  = -lm
SRC     = ../src
MODEL   = ../models
INCLUDE = ../include
TARGET  = compare_rk4_backward_euler
OUTPUT  = rk4_vs_backward_euler.csv
NVCC = nvcc
NVCCFLAGS = -std=c++11 -O2 -lineinfo

GPU_BENCHMARK = cpu_gpu_rk4_benchmark
GPU_BENCHMARK_SOURCES = \
	cpu_gpu_rk4_benchmark.cu \
	$(SRC)/rk4_gpu.cu \
	$(SRC)/rk4.c \
	$(SRC)/metric_graph.c \
	$(MODEL)/reaction_diffusion_fd.c
GPU_BENCHMARK_HEADERS = \
	$(INCLUDE)/rk4_gpu.h \
	$(INCLUDE)/rk4.h \
	$(INCLUDE)/metric_graph.h \
	$(MODEL)/reaction_diffusion_fd.h

GPU_ONLY_BENCHMARK = gpu_rk4_benchmark
GPU_ONLY_BENCHMARK_SOURCES = \
	gpu_rk4_benchmark.cu \
	$(SRC)/rk4_gpu.cu \
	$(SRC)/metric_graph.c \
	$(MODEL)/reaction_diffusion_fd.c
GPU_ONLY_BENCHMARK_HEADERS = \
	$(INCLUDE)/rk4_gpu.h \
	$(INCLUDE)/metric_graph.h \
	$(MODEL)/reaction_diffusion_fd.h

GPU_ONLY_BENCHMARK_COALESCED = gpu_rk4_benchmark_coalesced
GPU_ONLY_BENCHMARK_COALESCED_SOURCES = \
	gpu_rk4_benchmark_coalesced.cu \
	$(SRC)/rk4_gpu_coalesced.cu \
	$(SRC)/metric_graph.c \
	$(MODEL)/reaction_diffusion_fd.c
GPU_ONLY_BENCHMARK_COALESCED_HEADERS = \
	$(INCLUDE)/rk4_gpu.h \
	$(INCLUDE)/metric_graph.h \
	$(MODEL)/reaction_diffusion_fd.h

GPU_VARY_DIFFUSION = gpu_vary_diffusion
GPU_VARY_DIFFUSION_SOURCES = \
	gpu_vary_diffusion.cu \
	$(SRC)/rk4_gpu.cu \
	$(SRC)/metric_graph.c \
	$(MODEL)/reaction_diffusion_fd.c
GPU_VARY_DIFFUSION_HEADERS = \
	$(INCLUDE)/rk4_gpu.h \
	$(INCLUDE)/metric_graph.h \
	$(MODEL)/reaction_diffusion_fd.h

all: $(TARGET) $(GPU_BENCHMARK) $(GPU_ONLY_BENCHMARK) $(GPU_ONLY_BENCHMARK_COALESCED) $(GPU_VARY_DIFFUSION)

cpu: $(TARGET)

gpu: $(GPU_BENCHMARK) $(GPU_ONLY_BENCHMARK) $(GPU_ONLY_BENCHMARK_COALESCED) $(GPU_VARY_DIFFUSION)

$(TARGET): compare_rk4_backward_euler.c $(SRC)/rk4.c $(INCLUDE)/rk4.h $(SRC)/backward_euler.c $(INCLUDE)/backward_euler.h $(SRC)/metric_graph.c $(INCLUDE)/metric_graph.h $(MODEL)/reaction_diffusion_fd.c $(MODEL)/reaction_diffusion_fd.h $(SRC)/lu_factorization.c $(INCLUDE)/lu_factorization.h $(SRC)/lu_solve.c $(INCLUDE)/lu_solve.h
	$(CC) $(CFLAGS) -I$(INCLUDE) -I$(MODEL) -I$(SRC) -o $@ compare_rk4_backward_euler.c $(SRC)/rk4.c $(SRC)/backward_euler.c $(SRC)/metric_graph.c $(MODEL)/reaction_diffusion_fd.c $(SRC)/lu_factorization.c $(SRC)/lu_solve.c $(LDLIBS)

run: $(TARGET)
	./$(TARGET) $(OUTPUT)

$(GPU_BENCHMARK): $(GPU_BENCHMARK_SOURCES) $(GPU_BENCHMARK_HEADERS)
	$(NVCC) $(NVCCFLAGS) -I$(INCLUDE) -I$(MODEL) -o $@ \
		$(GPU_BENCHMARK_SOURCES) $(LDLIBS)

$(GPU_ONLY_BENCHMARK): $(GPU_ONLY_BENCHMARK_SOURCES) $(GPU_ONLY_BENCHMARK_HEADERS)
	$(NVCC) $(NVCCFLAGS) -I$(INCLUDE) -I$(MODEL) -o $@ \
		$(GPU_ONLY_BENCHMARK_SOURCES) $(LDLIBS)

$(GPU_ONLY_BENCHMARK_COALESCED): $(GPU_ONLY_BENCHMARK_COALESCED_SOURCES) $(GPU_ONLY_BENCHMARK_COALESCED_HEADERS)
	$(NVCC) $(NVCCFLAGS) -I$(INCLUDE) -I$(MODEL) -o $@ \
		$(GPU_ONLY_BENCHMARK_COALESCED_SOURCES) $(LDLIBS)

$(GPU_VARY_DIFFUSION): $(GPU_VARY_DIFFUSION_SOURCES) $(GPU_VARY_DIFFUSION_HEADERS)
	$(NVCC) $(NVCCFLAGS) -I$(INCLUDE) -I$(MODEL) -o $@ \
		$(GPU_VARY_DIFFUSION_SOURCES) $(LDLIBS)

run_gpu_benchmark: $(GPU_BENCHMARK)
	sh ./run_cpu_gpu_rk4_benchmark.sh

run_gpu_only_benchmark: $(GPU_ONLY_BENCHMARK)
	sh ./run_gpu_rk4_benchmark.sh

clean:
	rm -f $(TARGET) $(GPU_BENCHMARK) $(GPU_ONLY_BENCHMARK) $(GPU_ONLY_BENCHMARK_COALESCED) $(GPU_VARY_DIFFUSION)

.PHONY: all cpu gpu run run_gpu_benchmark run_gpu_only_benchmark clean
