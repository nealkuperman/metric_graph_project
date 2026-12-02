#include <cuda_runtime.h>

#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

extern "C" {
#include "../include/metric_graph.h"
#include "../models/reaction_diffusion_fd.h"
#include "../include/rk4.h"
}

#include "../include/rk4_gpu.h"

#define NUM_EDGES 3
#define NUM_STEPS 20

static void check_cuda(cudaError_t status, const char *operation) {
    if (status != cudaSuccess) {
        fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(status));
        exit(EXIT_FAILURE);
    }
}


static int compare_device_vector(const char *name, const double *cpu, const double *device, int n) {
    size_t bytes = (size_t)n * sizeof(double);
    double *gpu = (double *)malloc(bytes);

    if (gpu == NULL) {
        fprintf(stderr, "Could not allocate comparison vector\n");
        return 1;
    }

    check_cuda(cudaMemcpy(gpu, device, bytes, cudaMemcpyDeviceToHost), "Copy GPU vector to CPU");

    double max_difference = 0.0;
    int failed = 0;

    for (int i = 0; i < n; i++) {
        double difference = fabs(cpu[i] - gpu[i]);
        if (difference > max_difference) {
            max_difference = difference;
        }

        double tolerance = 1e-11 * (1.0 + fabs(cpu[i]));
        if (!(difference <= tolerance)) {
            fprintf(stderr, "%s[%d]: CPU = %.17g, GPU = %.17g\n", name, i, cpu[i], gpu[i]);
            failed = 1;
        }
    }

    printf("%s: max |CPU - GPU| = %.3g\n", name, max_difference);

    free(gpu);
    return failed;
}

static int initialize_graph(Edge *edges, int N, double dt, double h, double *u_init) {
    const double pi = acos(-1.0);
    const double coefficient[NUM_EDGES] = {1.0, -2.0, 1.0};

    // Initial condition on the three edges.
    for (int e = 0; e < NUM_EDGES; e++) {
        for (int j = 1; j < edges[e].N; j++) {
            int i = metric_graph_node_index(&edges[e], j);
            double x = j * edges[e].h;
            u_init[i] = cos(pi * x) + coefficient[e] * sin(2.0 * pi * x);
        }
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "Usage: %s intervals_per_edge\n", argv[0]);
        return EXIT_FAILURE;
    }

    int N = atoi(argv[1]);
    if (N < 3) {
        fprintf(stderr, "Enter an integer N of at least 3\n");
        return EXIT_FAILURE;
    }

    Edge edges[NUM_EDGES] = {};
    for (int e = 0; e < NUM_EDGES; e++) {
        edges[e].edge_id = e;
        edges[e].start_node = 0;
        edges[e].end_node = 1;
        edges[e].length = 1.0;
        edges[e].d = 1.0;
        edges[e].alpha = 2.0;
        edges[e].h = 1.0 / N;
    }

    int n = metric_graph_initialize_edges(edges, NUM_EDGES, 3);
    if (n != NUM_EDGES * (N - 1)) {
        fprintf(stderr, "graph not initialized correctly\n");
        return EXIT_FAILURE;
    }

    double *A, *cpu_old, *cpu_new, *cpu_k1, *cpu_k2, *cpu_k3, *cpu_k4, *cpu_stage;
    double *A_d, *old_d, *new_d;
    double *k1_d, *k2_d, *k3_d, *k4_d, *stage_d;
    size_t vector_bytes, matrix_bytes;

    const double h = edges[0].h;
    const double dt = 0.1 * h * h;

    vector_bytes = (size_t)n * sizeof(double);
    matrix_bytes = (size_t)n * (size_t)n * sizeof(double);

    A = (double *)malloc(matrix_bytes);
    cpu_old = (double *)malloc(vector_bytes);
    cpu_new = (double *)malloc(vector_bytes);
    cpu_k1 = (double *)malloc(vector_bytes);
    cpu_k2 = (double *)malloc(vector_bytes);
    cpu_k3 = (double *)malloc(vector_bytes);
    cpu_k4 = (double *)malloc(vector_bytes);
    cpu_stage = (double *)malloc(vector_bytes);

    if (A == NULL || cpu_old == NULL || cpu_new == NULL ||
        cpu_k1 == NULL || cpu_k2 == NULL || cpu_k3 == NULL ||
        cpu_k4 == NULL || cpu_stage == NULL) {
        fprintf(stderr, "CPU allocation failed\n");
        return EXIT_FAILURE;
    }
    
    if (reaction_diffusion_assemble_A(A, n, edges, NUM_EDGES) != 0) {
        fprintf(stderr, "Matrix assembly failed\n");
        return EXIT_FAILURE;
    }

    initialize_graph(edges, N, dt, h, cpu_old);

    check_cuda(cudaMalloc((void **)&A_d, matrix_bytes), "Allocate GPU A");
    check_cuda(cudaMalloc((void **)&old_d, vector_bytes), "Allocate GPU old vector");
    check_cuda(cudaMalloc((void **)&new_d, vector_bytes), "Allocate GPU new vector");
    check_cuda(cudaMalloc((void **)&k1_d, vector_bytes), "Allocate GPU k1");
    check_cuda(cudaMalloc((void **)&k2_d, vector_bytes), "Allocate GPU k2");
    check_cuda(cudaMalloc((void **)&k3_d, vector_bytes), "Allocate GPU k3");
    check_cuda(cudaMalloc((void **)&k4_d, vector_bytes), "Allocate GPU k4");
    check_cuda(cudaMalloc((void **)&stage_d, vector_bytes), "Allocate GPU stage");

    check_cuda(cudaMemcpy(A_d, A, matrix_bytes, cudaMemcpyHostToDevice), "Copy A to GPU");
    check_cuda(cudaMemcpy(old_d, cpu_old, vector_bytes, cudaMemcpyHostToDevice), "Copy initial vector to GPU");

    printf("N = %d intervals per edge, n = %d unknowns, dt = %.5f\n", N, n, dt);

    /* Compare all intermediate vectors after the first step. */
    rk4_step(A, n, dt, cpu_old, cpu_new,
             NULL, NULL, NULL,
             cpu_k1, cpu_k2, cpu_k3, cpu_k4, cpu_stage);

    check_cuda(gpu_rk4_step(A_d, n, dt, old_d, new_d,
                            NULL, NULL, NULL,
                            k1_d, k2_d, k3_d, k4_d, stage_d),
                            "Launch first GPU RK4 step"
    );

    // sync and check for GPU/CUDA errors during first step
    check_cuda(cudaDeviceSynchronize(), "Run first GPU RK4 step");

    int failed = 0;
    if (compare_device_vector("k1", cpu_k1, k1_d, n)) failed = 1;
    if (compare_device_vector("k2", cpu_k2, k2_d, n)) failed = 1;
    if (compare_device_vector("k3", cpu_k3, k3_d, n)) failed = 1;
    if (compare_device_vector("k4", cpu_k4, k4_d, n)) failed = 1;
    if (compare_device_vector("u_stage", cpu_stage, stage_d, n)) failed = 1;
    if (compare_device_vector("one-step solution",  cpu_new, new_d, n)) failed = 1;

    /* The first result becomes the input to step 2. */
    double *temporary = cpu_old;
    cpu_old = cpu_new;
    cpu_new = temporary;

    temporary = old_d;
    old_d = new_d;
    new_d = temporary;

    for (int step = 2; step <= NUM_STEPS; step++) {
        rk4_step(A, n, dt, cpu_old, cpu_new,
                 NULL, NULL, NULL,
                 cpu_k1, cpu_k2, cpu_k3, cpu_k4, cpu_stage
        );

        check_cuda(gpu_rk4_step(A_d, n, dt, old_d, new_d,
                                NULL, NULL, NULL,
                                k1_d, k2_d, k3_d, k4_d, stage_d),
                                "Launch GPU RK4 step"
        );

        temporary = cpu_old;
        cpu_old = cpu_new;
        cpu_new = temporary;

        temporary = old_d;
        old_d = new_d;
        new_d = temporary;
    }

    // sync and check for GPU/CUDA errors during remaining steps
    check_cuda(cudaDeviceSynchronize(), "Run remaining GPU RK4 steps");

    if (compare_device_vector("20-step solution", cpu_old, old_d, n)) failed = 1;
    
    check_cuda(cudaFree(A_d), "Free GPU A");
    check_cuda(cudaFree(old_d), "Free GPU old vector");
    check_cuda(cudaFree(new_d), "Free GPU new vector");
    check_cuda(cudaFree(k1_d), "Free GPU k1");
    check_cuda(cudaFree(k2_d), "Free GPU k2");
    check_cuda(cudaFree(k3_d), "Free GPU k3");
    check_cuda(cudaFree(k4_d), "Free GPU k4");
    check_cuda(cudaFree(stage_d), "Free GPU stage");

    free(A);
    free(cpu_old);
    free(cpu_new);
    free(cpu_k1);
    free(cpu_k2);
    free(cpu_k3);
    free(cpu_k4);
    free(cpu_stage);

    if (failed) {
        fprintf(stderr, "CPU and GPU RK4 results differ\n");
        return EXIT_FAILURE;
    }

    printf("CPU and GPU RK4 results match\n");
    return EXIT_SUCCESS;
}

