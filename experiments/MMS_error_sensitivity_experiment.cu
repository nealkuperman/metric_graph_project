#include <cuda_runtime.h>

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

extern "C" {
#include "metric_graph.h"
#include "reaction_diffusion_fd.h"
#include "rk4.h"
}


/*

Metric Graph: Pumpkin with 3 edges, 2 vertices.

PDE: del^2 u_e / delt^2 = del^2 u_e / delx^2 + 2u_e, 0 < x < 1, 0 < t <= 0.1

Initial condition: U_e(x,0) = C_e * sin(2*pi*x), (C_0, C_1, C_2) = (1, -2, 1)

Solution:U_e(x, t) = C_e * e^((2-4pi^2)t) * sin(2pi*x)


*/


#define NUM_EDGES 3

static const double coefficient[NUM_EDGES] = {1.0, -2.0, 1.0};
static const double final_time = 0.1;

static void check_cuda(cudaError_t status, const char *operation) {
    if (status != cudaSuccess) {
        fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(status));
        exit(EXIT_FAILURE);
    }
}

static double get_current_time_ms(void) {
    struct timespec time;
    clock_gettime(CLOCK_MONOTONIC, &time);
    return 1000.0 * time.tv_sec + 1e-6 * time.tv_nsec;
}

/* One thread computes one row of A*u. */
__global__ void apply_A_kernel(const double *A, const double *u, double *result, int n) {
    /*

    Compute matrix-vector product A*u

    A is the coefficient matrix of the discretized PDE
    u is the solution vector
    result is the vector where the matrix-vector product will be stored
    n is the number of rows/columns in the matrix, and also the length of the U and the solution vector
    */
    
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (row >= n){ //return right away if row is out of bounds
        return;
    }

    double sum = 0.0;
    for (int col = 0; col < n; col++) {
        sum += A[(size_t)row * n + col] * u[col];
    }
    result[row] = sum;
}

__global__ void make_stage_kernel(const double *u_old, const double *k, double scale, double *u_stage, int n) {
    
    /*
    Compute u_stage = u_old + scale * k, where u_stage is for the k-th + 1 stage of the RK4 method

    u_old is the solution vector at the previous time step
    k is the k-th stage of the RK4 method
    u_stage is the stage vector
    n is the number of rows/columns in the matrix, and also the length of the U and the solution vector
    */

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n){
        return;
    }

    u_stage[i] = u_old[i] + scale * k[i];
}

__global__ void finish_step_kernel(const double *u_old,
                                   const double *k1, const double *k2,
                                   const double *k3, const double *k4,
                                   double dt, double *u_new, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (i >= n){
        return;
    }
    
    u_new[i] = u_old[i] + (dt / 6.0) *
        (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
}

static void gpu_rk4_step(const double *A, int n, double dt,
                         const double *u_old, double *u_new,
                         double *k1, double *k2, double *k3, double *k4,
                         double *u_stage) {
    */

    */

    const int threads = 128;
    const int blocks = (n + threads - 1) / threads;

    apply_A_kernel<<<blocks, threads>>>(A, u_old, k1, n);
    make_stage_kernel<<<blocks, threads>>>(u_old, k1, 0.5 * dt, u_stage, n);

    apply_A_kernel<<<blocks, threads>>>(A, u_stage, k2, n);
    make_stage_kernel<<<blocks, threads>>>(u_old, k2, 0.5 * dt, u_stage, n);

    apply_A_kernel<<<blocks, threads>>>(A, u_stage, k3, n);
    make_stage_kernel<<<blocks, threads>>>(u_old, k3, dt, u_stage, n);

    apply_A_kernel<<<blocks, threads>>>(A, u_stage, k4, n);
    finish_step_kernel<<<blocks, threads>>>(u_old, k1, k2, k3, k4, dt, u_new, n);
}

int main(int argc, char **argv) {
    if (argc == 2 && strcmp(argv[1], "--header") == 0) {
        puts("rep,N,n,steps,h,dt,cpu_ms,gpu_wall_ms,gpu_event_ms,"
             "cpu_pde_error,gpu_pde_error,cpu_time_error,"
             "gpu_time_error,cpu_gpu_difference");
        return EXIT_SUCCESS;
    }

    if (argc != 4) {
        fprintf(stderr, "Usage: %s N steps repetition\n", argv[0]);
        return EXIT_FAILURE;
    }

    int N = atoi(argv[1]);
    int steps = atoi(argv[2]);
    int repetition = atoi(argv[3]);
    if (N < 3 || steps < 1 || repetition < 1) {
        fprintf(stderr, "N must be at least 3; steps and repetition must be positive\n");
        return EXIT_FAILURE;
    }

    const double pi = acos(-1.0);
    const double dt = final_time / steps;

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
        fprintf(stderr, "Could not initialize N=%d grid\n", N);
        return EXIT_FAILURE;
    }

    const double h = edges[0].h;
    const size_t vector_bytes = (size_t)n * sizeof(double);
    const size_t matrix_bytes = (size_t)n * (size_t)n * sizeof(double);

    double *A = (double *)malloc(matrix_bytes);
    double *initial = (double *)malloc(vector_bytes);
    double *cpu_old = (double *)malloc(vector_bytes);
    double *cpu_new = (double *)malloc(vector_bytes);
    double *cpu_k1 = (double *)malloc(vector_bytes);
    double *cpu_k2 = (double *)malloc(vector_bytes);
    double *cpu_k3 = (double *)malloc(vector_bytes);
    double *cpu_k4 = (double *)malloc(vector_bytes);
    double *cpu_stage = (double *)malloc(vector_bytes);
    double *gpu_result = (double *)malloc(vector_bytes);

    if (!A || !initial || !cpu_old || !cpu_new ||
        !cpu_k1 || !cpu_k2 || !cpu_k3 || !cpu_k4 ||
        !cpu_stage || !gpu_result) {
        fprintf(stderr, "Host allocation failed\n");
        return EXIT_FAILURE;
    }

    if (reaction_diffusion_assemble_A(A, n, edges, NUM_EDGES) != 0) {
        fprintf(stderr, "Matrix assembly failed\n");
        return EXIT_FAILURE;
    }

    for (int e = 0; e < NUM_EDGES; e++) {
        for (int j = 1; j < edges[e].N; j++) {
            int i = metric_graph_node_index(&edges[e], j);
            double x = j * edges[e].h;
            initial[i] = coefficient[e] * sin(2.0 * pi * x);
        }
    }
    memcpy(cpu_old, initial, vector_bytes);

    double *A_d, *old_d, *new_d;
    double *k1_d, *k2_d, *k3_d, *k4_d, *stage_d;

    check_cuda(cudaMalloc((void **)&A_d, matrix_bytes), "Allocate GPU A");
    check_cuda(cudaMalloc((void **)&old_d, vector_bytes), "Allocate GPU old");
    check_cuda(cudaMalloc((void **)&new_d, vector_bytes), "Allocate GPU new");
    check_cuda(cudaMalloc((void **)&k1_d, vector_bytes), "Allocate GPU k1");
    check_cuda(cudaMalloc((void **)&k2_d, vector_bytes), "Allocate GPU k2");
    check_cuda(cudaMalloc((void **)&k3_d, vector_bytes), "Allocate GPU k3");
    check_cuda(cudaMalloc((void **)&k4_d, vector_bytes), "Allocate GPU k4");
    check_cuda(cudaMalloc((void **)&stage_d, vector_bytes), "Allocate GPU stage");

    check_cuda(cudaMemcpy(A_d, A, matrix_bytes, cudaMemcpyHostToDevice),
               "Copy A to GPU");
    check_cuda(cudaMemcpy(old_d, initial, vector_bytes, cudaMemcpyHostToDevice),
               "Copy initial vector to GPU");

    /* Warm up both implementations, then restore the initial vector. */
    rk4_step(A, n, dt, cpu_old, cpu_new,
             NULL, NULL, NULL,
             cpu_k1, cpu_k2, cpu_k3, cpu_k4, cpu_stage);
    memcpy(cpu_old, initial, vector_bytes);

    gpu_rk4_step(A_d, n, dt, old_d, new_d,
                 k1_d, k2_d, k3_d, k4_d, stage_d);
    check_cuda(cudaDeviceSynchronize(), "GPU warmup");
    check_cuda(cudaMemcpy(old_d, initial, vector_bytes, cudaMemcpyHostToDevice),
               "Restore GPU initial vector");

    double cpu_start = get_current_time_ms();
    for (int step = 0; step < steps; step++) {
        rk4_step(A, n, dt, cpu_old, cpu_new,
                 NULL, NULL, NULL,
                 cpu_k1, cpu_k2, cpu_k3, cpu_k4, cpu_stage);

        double *temporary = cpu_old;
        cpu_old = cpu_new;
        cpu_new = temporary;
    }
    double cpu_ms = get_current_time_ms() - cpu_start;

    cudaEvent_t start_event, stop_event;
    check_cuda(cudaEventCreate(&start_event), "Create start event");
    check_cuda(cudaEventCreate(&stop_event), "Create stop event");

    check_cuda(cudaEventRecord(start_event), "Record start event");
    double gpu_start = get_current_time_ms();

    for (int step = 0; step < steps; step++) {
        gpu_rk4_step(A_d, n, dt, old_d, new_d,
                     k1_d, k2_d, k3_d, k4_d, stage_d);

        double *temporary = old_d;
        old_d = new_d;
        new_d = temporary;
    }

    check_cuda(cudaGetLastError(), "Launch GPU RK4 kernels");
    check_cuda(cudaEventRecord(stop_event), "Record stop event");
    check_cuda(cudaEventSynchronize(stop_event), "Complete GPU RK4 steps");
    double gpu_wall_ms = get_current_time_ms() - gpu_start;

    float gpu_event_ms = 0.0f;
    check_cuda(cudaEventElapsedTime(&gpu_event_ms, start_event, stop_event),
               "Measure GPU time");

    check_cuda(cudaMemcpy(gpu_result, old_d, vector_bytes,
                          cudaMemcpyDeviceToHost),
               "Copy GPU result to CPU");

    /*
     * Continuous PDE eigenvalue and spatially discretized eigenvalue.
     * Comparing with the latter isolates RK4 time error.
     */
    const double lambda_pde = 2.0 - 4.0 * pi * pi;
    const double s = sin(pi / N);
    const double lambda_grid = 2.0 - 4.0 * s * s / (h * h);

    double cpu_pde_error = 0.0, gpu_pde_error = 0.0;
    double cpu_time_error = 0.0, gpu_time_error = 0.0;
    double cpu_gpu_difference = 0.0;

    for (int e = 0; e < NUM_EDGES; e++) {
        for (int j = 1; j < edges[e].N; j++) {
            int i = metric_graph_node_index(&edges[e], j);
            double x = j * edges[e].h;
            double shape = coefficient[e] * sin(2.0 * pi * x);
            double exact_pde = shape * exp(lambda_pde * final_time);
            double exact_grid = shape * exp(lambda_grid * final_time);

            double a = fabs(cpu_old[i] - exact_pde);
            double b = fabs(gpu_result[i] - exact_pde);
            double c = fabs(cpu_old[i] - exact_grid);
            double d = fabs(gpu_result[i] - exact_grid);
            double difference = fabs(cpu_old[i] - gpu_result[i]);

            if (a > cpu_pde_error) cpu_pde_error = a;
            if (b > gpu_pde_error) gpu_pde_error = b;
            if (c > cpu_time_error) cpu_time_error = c;
            if (d > gpu_time_error) gpu_time_error = d;
            if (difference > cpu_gpu_difference)
                cpu_gpu_difference = difference;
        }
    }

    if (!(cpu_gpu_difference <= 1e-9)) {
        fprintf(stderr, "CPU and GPU differ by %.12g\n", cpu_gpu_difference);
        return EXIT_FAILURE;
    }

    printf("%d,%d,%d,%d,%.17g,%.17g,%.6f,%.6f,%.6f,"
           "%.12g,%.12g,%.12g,%.12g,%.12g\n",
           repetition, N, n, steps, h, dt,
           cpu_ms, gpu_wall_ms, (double)gpu_event_ms,
           cpu_pde_error, gpu_pde_error,
           cpu_time_error, gpu_time_error, cpu_gpu_difference);

    check_cuda(cudaEventDestroy(start_event), "Destroy start event");
    check_cuda(cudaEventDestroy(stop_event), "Destroy stop event");

    check_cuda(cudaFree(A_d), "Free GPU A");
    check_cuda(cudaFree(old_d), "Free GPU old");
    check_cuda(cudaFree(new_d), "Free GPU new");
    check_cuda(cudaFree(k1_d), "Free GPU k1");
    check_cuda(cudaFree(k2_d), "Free GPU k2");
    check_cuda(cudaFree(k3_d), "Free GPU k3");
    check_cuda(cudaFree(k4_d), "Free GPU k4");
    check_cuda(cudaFree(stage_d), "Free GPU stage");

    free(A);
    free(initial);
    free(cpu_old);
    free(cpu_new);
    free(cpu_k1);
    free(cpu_k2);
    free(cpu_k3);
    free(cpu_k4);
    free(cpu_stage);
    free(gpu_result);

    return EXIT_SUCCESS;
}