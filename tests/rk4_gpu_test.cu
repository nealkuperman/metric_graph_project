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






int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "Usage: %s intervals_per_edge\n", argv[0]);
        return EXIT_FAILURE;
    }

    char *end = NULL;
    long requested_N = strtol(argv[1], &end, 10);
    if (end == argv[1] || *end != '\0' ||
        requested_N < 3 || requested_N > INT_MAX / 3) {
        fprintf(stderr, "Enter an integer N of at least 3\n");
        return EXIT_FAILURE;
    }
    int N = (int)requested_N;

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
        fprintf(stderr, "Could not initialize the graph grid\n");
        return EXIT_FAILURE;
    }

    const double h = edges[0].h;
    const double dt = 0.1 * h * h;
    const double pi = acos(-1.0);
    const double coefficient[NUM_EDGES] = {1.0, -2.0, 1.0};

    const size_t vector_bytes = (size_t)n * sizeof(double);
    const size_t matrix_bytes = (size_t)n * (size_t)n * sizeof(double);

    double *A = (double *)malloc(matrix_bytes);
    double *cpu_old = (double *)malloc(vector_bytes);
    double *cpu_new = (double *)malloc(vector_bytes);
    double *cpu_k1 = (double *)malloc(vector_bytes);
    double *cpu_k2 = (double *)malloc(vector_bytes);
    double *cpu_k3 = (double *)malloc(vector_bytes);
    double *cpu_k4 = (double *)malloc(vector_bytes);
    double *cpu_stage = (double *)malloc(vector_bytes);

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

    /* Initial condition on the three edges. */
    for (int e = 0; e < NUM_EDGES; e++) {
        for (int j = 1; j < edges[e].N; j++) {
            int i = metric_graph_node_index(&edges[e], j);
            double x = j * edges[e].h;
            cpu_old[i] = cos(pi * x)
                       + coefficient[e] * sin(2.0 * pi * x);
        }
    }

    double *A_d, *old_d, *new_d;
    double *k1_d, *k2_d, *k3_d, *k4_d, *stage_d;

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

    printf("N = %d intervals per edge, n = %d unknowns, dt = %.8g\n", N, n, dt);

    /* Compare all intermediate vectors after the first step. */
    rk4_step(A, n, dt, cpu_old, cpu_new,
             NULL, NULL, NULL,
             cpu_k1, cpu_k2, cpu_k3, cpu_k4, cpu_stage);

    check_cuda(gpu_rk4_step(A_d, n, dt, old_d, new_d,
                            NULL, NULL, NULL,
                            k1_d, k2_d, k3_d, k4_d, stage_d),
                            "Launch first GPU RK4 step"
    );
    check_cuda(cudaDeviceSynchronize(), "Run first GPU RK4 step");

    int failed = 0;
    if (compare_device_vector("k1", cpu_k1, k1_d, n)) failed = 1;
    if (compare_device_vector("k2", cpu_k2, k2_d, n)) failed = 1;
    if (compare_device_vector("k3", cpu_k3, k3_d, n)) failed = 1;
    if (compare_device_vector("k4", cpu_k4, k4_d, n)) failed = 1;
    if (compare_device_vector("u_stage", cpu_stage, stage_d, n))
        failed = 1;
    if (compare_device_vector("one-step solution",
                              cpu_new, new_d, n)) failed = 1;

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
                 cpu_k1, cpu_k2, cpu_k3, cpu_k4, cpu_stage);

        check_cuda(
            gpu_rk4_step(A_d, n, dt, old_d, new_d,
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

    check_cuda(cudaDeviceSynchronize(), "Run remaining GPU RK4 steps");

    if (compare_device_vector("20-step solution",
                              cpu_old, old_d, n)) {
        failed = 1;
    }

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

    puts("CPU and GPU RK4 results match");
    return EXIT_SUCCESS;
}


// int main(void) {
//     /*
//      * A for three parallel edges, each with N=3 intervals,
//      * diffusion d=1, and reaction alpha=2.
//      * It is stored row by row, as in the CPU code.
//      */
//     const double A[NUM_NODES * NUM_NODES] = {
//         -12,  8,  4, -1,  4, -1,
//           8,-12, -1,  4, -1,  4,
//           4, -1,-12,  8,  4, -1,
//          -1,  4,  8,-12, -1,  4,
//           4, -1,  4, -1,-12,  8,
//          -1,  4, -1,  4,  8,-12
//     };

//     double *A_d, *U_old_d, *U_new_d, *k1_d, *k2_d, *k3_d, *k4_d, *stage_d;
//     const double dt = 0.1;
//     const size_t vector_bytes = NUM_NODES * sizeof(double);
//     const size_t matrix_bytes = NUM_NODES * NUM_NODES * sizeof(double);

//     /* A nonconstant initial vector exercises different matrix rows. */
//     double cpu_old[NUM_NODES] = {1.0, -0.5, 0.25, 2.0, -1.0, 0.75};
//     double cpu_new[NUM_NODES];
//     double cpu_k1[NUM_NODES], cpu_k2[NUM_NODES], cpu_k3[NUM_NODES], cpu_k4[NUM_NODES];
//     double cpu_stage[NUM_NODES];

//     // GPU Memory Allocation
//     check_cuda(cudaMalloc((void **)&A_d, matrix_bytes), "cudaMalloc");
//     check_cuda(cudaMalloc((void **)&U_old_d, vector_bytes), "cudaMalloc");
//     check_cuda(cudaMalloc((void **)&U_new_d, vector_bytes), "cudaMalloc");
//     check_cuda(cudaMalloc((void **)&k1_d, vector_bytes), "cudaMalloc");
//     check_cuda(cudaMalloc((void **)&k2_d, vector_bytes), "cudaMalloc");
//     check_cuda(cudaMalloc((void **)&k3_d, vector_bytes), "cudaMalloc");
//     check_cuda(cudaMalloc((void **)&k4_d, vector_bytes), "cudaMalloc");
//     check_cuda(cudaMalloc((void **)&stage_d, vector_bytes), "cudaMalloc");

//     // Host -> GPU Copy
//     check_cuda(cudaMemcpy(A_d, A, matrix_bytes, cudaMemcpyHostToDevice), "Copy A to GPU");
//     check_cuda(cudaMemcpy(U_old_d, cpu_old, vector_bytes, cudaMemcpyHostToDevice), "Copy initial solution vector to GPU");

//     // Run one step on CPU and GPU to make sure they are equal and everything is working correctly
//     rk4_step(A, NUM_NODES, dt, cpu_old, cpu_new,
//              NULL, NULL, NULL,
//              cpu_k1, cpu_k2, cpu_k3, cpu_k4, cpu_stage);

//     check_cuda(gpu_rk4_step(A_d, NUM_NODES, dt, U_old_d, U_new_d,
//                  NULL, NULL, NULL,
//                  k1_d, k2_d, k3_d, k4_d, stage_d),
//     "Launch GPU RK4 step");


//     check_cuda(cudaDeviceSynchronize(), "Run first RK4 step");

//     int failed = 0;
//     if (compare_device_vector("k1", cpu_k1, k1_d, NUM_NODES) != 0) failed = 1;
//     if (compare_device_vector("k2", cpu_k2, k2_d, NUM_NODES) != 0) failed = 1;
//     if (compare_device_vector("k3", cpu_k3, k3_d, NUM_NODES) != 0) failed = 1;
//     if (compare_device_vector("k4", cpu_k4, k4_d, NUM_NODES) != 0) failed = 1;
//     if (compare_device_vector("u_stage", cpu_stage, stage_d, NUM_NODES) != 0) failed = 1;
//     if (compare_device_vector("one-step solution", cpu_new, U_new_d, NUM_NODES) != 0) failed = 1;


//     /* Make the first result the input to step 2. */
//     memcpy(cpu_old, cpu_new, vector_bytes);
//     double *temporary = U_old_d;
//     U_old_d = U_new_d;
//     U_new_d = temporary;

//     for (int step = 2; step <= NUM_STEPS; step++) {
//         rk4_step(A, NUM_NODES, dt, cpu_old, cpu_new,
//                  NULL, NULL, NULL,
//                  cpu_k1, cpu_k2, cpu_k3, cpu_k4, cpu_stage);

//         check_cuda(gpu_rk4_step(A_d, NUM_NODES, dt, U_old_d, U_new_d,
//                         NULL, NULL, NULL,
//                         k1_d, k2_d, k3_d, k4_d, stage_d),
//                         "Launch GPU RK4 step");

//         memcpy(cpu_old, cpu_new, vector_bytes);
//         temporary = U_old_d;
//         U_old_d = U_new_d;
//         U_new_d = temporary;
//     }

//     check_cuda(cudaDeviceSynchronize(), "Run remaining RK4 steps");
//     if (compare_device_vector("20-step solution", cpu_old, U_old_d, NUM_NODES) != 0) failed = 1;

//     check_cuda(cudaFree(A_d), "Free A");
//     check_cuda(cudaFree(U_old_d), "Free U_old");
//     check_cuda(cudaFree(U_new_d), "Free U_new");
//     check_cuda(cudaFree(k1_d), "Free k1");
//     check_cuda(cudaFree(k2_d), "Free k2");
//     check_cuda(cudaFree(k3_d), "Free k3");
//     check_cuda(cudaFree(k4_d), "Free k4");
//     check_cuda(cudaFree(stage_d), "Free stage");

//     if (failed) {
//         fprintf(stderr, "GPU and CPU RK4 results differ\n");
//         return EXIT_FAILURE;
//     }

//     puts("GPU and CPU RK4 results match");
//     return EXIT_SUCCESS;
// }