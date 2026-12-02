CC       = cc
CFLAGS   = -std=c11 -Wall -Wextra
LDLIBS   = -lm
SRC      = ../src
MODEL    = ../models
INCLUDE  = ../include
CPPFLAGS = -I$(INCLUDE) -I$(MODEL)

NVCC      = nvcc
NVCCFLAGS = -std=c++11 -O2
GPU_TESTS = test_rk4_gpu

TESTS = \
    test_lu_factorization \
    test_lu_solve \
    test_reaction_diffusion_fd \
    test_backward_euler \
    test_manufactured_solution \
    test_rk4 \
    test_manufactured_solution_rk4 \
    test_rk4_gpu

LU_FACTORIZATION_SOURCES = \
    test_lu_factorization.c \
    $(SRC)/lu_factorization.c
LU_FACTORIZATION_HEADERS = \
    $(INCLUDE)/lu_factorization.h

LU_SOLVE_SOURCES = \
    test_lu_solve.c \
    $(SRC)/lu_factorization.c \
    $(SRC)/lu_solve.c
LU_SOLVE_HEADERS = \
    $(INCLUDE)/lu_factorization.h \
    $(INCLUDE)/lu_solve.h

REACTION_DIFFUSION_SOURCES = \
    test_reaction_diffusion_fd.c \
    $(SRC)/metric_graph.c \
    $(MODEL)/reaction_diffusion_fd.c
REACTION_DIFFUSION_HEADERS = \
    $(INCLUDE)/metric_graph.h \
    $(MODEL)/reaction_diffusion_fd.h

BACKWARD_EULER_SOURCES = \
    test_backward_euler.c \
    $(SRC)/backward_euler.c \
    $(SRC)/metric_graph.c \
    $(MODEL)/reaction_diffusion_fd.c \
    $(SRC)/lu_factorization.c \
    $(SRC)/lu_solve.c
BACKWARD_EULER_HEADERS = \
    $(INCLUDE)/backward_euler.h \
    $(INCLUDE)/metric_graph.h \
    $(MODEL)/reaction_diffusion_fd.h \
    $(INCLUDE)/lu_factorization.h \
    $(INCLUDE)/lu_solve.h

MANUFACTURED_SOLUTION_SOURCES = \
    test_manufactured_solution.c \
    $(SRC)/backward_euler.c \
    $(SRC)/metric_graph.c \
    $(MODEL)/reaction_diffusion_fd.c \
    $(SRC)/lu_factorization.c \
    $(SRC)/lu_solve.c
MANUFACTURED_SOLUTION_HEADERS = \
    $(INCLUDE)/backward_euler.h \
    $(INCLUDE)/metric_graph.h \
    $(MODEL)/reaction_diffusion_fd.h \
    $(INCLUDE)/lu_factorization.h \
    $(INCLUDE)/lu_solve.h

RK4_SOURCES = \
    test_rk4.c \
    $(SRC)/rk4.c \
    $(SRC)/metric_graph.c \
    $(MODEL)/reaction_diffusion_fd.c
RK4_HEADERS = \
    $(INCLUDE)/rk4.h \
    $(INCLUDE)/metric_graph.h \
    $(MODEL)/reaction_diffusion_fd.h

RK4_MANUFACTURED_SOURCES = \
    test_manufactured_solution_rk4.c \
    $(SRC)/rk4.c \
    $(SRC)/metric_graph.c \
    $(MODEL)/reaction_diffusion_fd.c
RK4_MANUFACTURED_HEADERS = \
    $(INCLUDE)/rk4.h \
    $(INCLUDE)/metric_graph.h \
    $(MODEL)/reaction_diffusion_fd.h

RK4_GPU_SOURCES = \
    rk4_gpu_test.cu \
    $(SRC)/rk4_gpu.cu

RK4_GPU_HEADERS = \
    $(INCLUDE)/rk4_gpu.h \
    $(INCLUDE)/rk4.h \
    $(INCLUDE)/metric_graph.h \
    $(MODEL)/reaction_diffusion_fd.h

RK4_GPU_C_OBJECTS = \
    rk4_cpu_for_gpu.o \
    metric_graph_for_gpu.o \
    reaction_diffusion_for_gpu.o

all: $(TESTS)

test_lu_factorization: $(LU_FACTORIZATION_SOURCES) $(LU_FACTORIZATION_HEADERS)
	$(CC) $(CPPFLAGS) $(CFLAGS) -o $@ $(LU_FACTORIZATION_SOURCES) $(LDLIBS)

test_lu_solve: $(LU_SOLVE_SOURCES) $(LU_SOLVE_HEADERS)
	$(CC) $(CPPFLAGS) $(CFLAGS) -o $@ $(LU_SOLVE_SOURCES) $(LDLIBS)

test_reaction_diffusion_fd: $(REACTION_DIFFUSION_SOURCES) $(REACTION_DIFFUSION_HEADERS)
	$(CC) $(CPPFLAGS) $(CFLAGS) -o $@ $(REACTION_DIFFUSION_SOURCES) $(LDLIBS)

test_backward_euler: $(BACKWARD_EULER_SOURCES) $(BACKWARD_EULER_HEADERS)
	$(CC) $(CPPFLAGS) $(CFLAGS) -o $@ $(BACKWARD_EULER_SOURCES) $(LDLIBS)

test_manufactured_solution: $(MANUFACTURED_SOLUTION_SOURCES) $(MANUFACTURED_SOLUTION_HEADERS)
	$(CC) $(CPPFLAGS) $(CFLAGS) -o $@ $(MANUFACTURED_SOLUTION_SOURCES) $(LDLIBS)

test_rk4: $(RK4_SOURCES) $(RK4_HEADERS)
	$(CC) $(CPPFLAGS) $(CFLAGS) -o $@ $(RK4_SOURCES) $(LDLIBS)

test_manufactured_solution_rk4: $(RK4_MANUFACTURED_SOURCES) $(RK4_MANUFACTURED_HEADERS)
	$(CC) $(CPPFLAGS) $(CFLAGS) -o $@ $(RK4_MANUFACTURED_SOURCES) $(LDLIBS)

rk4_cpu_for_gpu.o: $(SRC)/rk4.c $(INCLUDE)/rk4.h
	$(CC) $(CPPFLAGS) $(CFLAGS) -c -o $@ $<

metric_graph_for_gpu.o: $(SRC)/metric_graph.c $(INCLUDE)/metric_graph.h
	$(CC) $(CPPFLAGS) $(CFLAGS) -c -o $@ $<

reaction_diffusion_for_gpu.o: $(MODEL)/reaction_diffusion_fd.c $(MODEL)/reaction_diffusion_fd.h $(INCLUDE)/metric_graph.h
	$(CC) $(CPPFLAGS) $(CFLAGS) -c -o $@ $<

test_rk4_gpu: $(RK4_GPU_SOURCES) $(RK4_GPU_HEADERS) $(RK4_GPU_C_OBJECTS)
	$(NVCC) $(CPPFLAGS) $(NVCCFLAGS) -o $@ \
	    $(RK4_GPU_SOURCES) $(RK4_GPU_C_OBJECTS) $(LDLIBS)

test: all
	@for t in $(TESTS); do \
		echo "=== $$t ==="; \
		./$$t || exit 1; \
	done

gpu: $(GPU_TESTS)

test_gpu: gpu
	./test_rk4_gpu


clean:
    rm -f $(TESTS) $(GPU_TESTS) $(RK4_GPU_CPU_OBJECT) test_lu
	rm -rf *.dSYM

.PHONY: all gpu test test_gpu clean