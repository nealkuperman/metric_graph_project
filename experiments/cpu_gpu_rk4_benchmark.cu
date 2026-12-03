#include <cuda_runtime.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

extern "C" {
#include "metric_graph.h"
#include "reaction_diffusion_fd.h"
#include "rk4.h"
}
#include "rk4_gpu.h"

#define NUM_EDGES 3

#define SAVE_EVERY 5

// The coefficients sum to zero, so the vertex fluxes cancel.
// needed to ensure kirchhoff condition and continuity are satisfied
static const double coefficient[NUM_EDGES] = {1.0, -2.0, 1.0};

typedef struct SolutionErrors {
    double cpu_pde_error;
    double gpu_pde_error;
    double cpu_gpu_difference;
} SolutionErrors;

static void check_cuda(cudaError_t status, const char *operation) {
    if (status != cudaSuccess) {
        fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(status));
        exit(EXIT_FAILURE);
    }
}

static double *allocate_host(size_t bytes) {
    double *pointer = (double *)malloc(bytes);
    if (pointer == NULL) {
        fprintf(stderr, "Host allocation failed (%zu bytes)\n", bytes);
        exit(EXIT_FAILURE);
    }
    return pointer;
}

static double *allocate_device(size_t bytes) {
    double *pointer = NULL;
    check_cuda(cudaMalloc((void **)&pointer, bytes), "cudaMalloc");
    return pointer;
}

static void print_header() {
    printf("run_id,N,n,h,T,steps,dt,cpu_ms,gpu_wall_ms,gpu_event_ms,"
           "cpu_pde_error,gpu_pde_error,cpu_gpu_difference\n");
}

// Exact continuous PDE solution for u_e(x,0) = coefficient[e]*sin(2*pi*x).
static double exact_pde_solution(int e, double x, double t) {
    const double pi = acos(-1.0);
    const double lambda = 2.0 - 4.0 * pi * pi;

    return coefficient[e] * sin(2.0 * pi * x) * exp(lambda * t);
}

static void set_initial_condition(Edge *edges, double *u_init) {
    for (int e = 0; e < NUM_EDGES; e++) {
        for (int j = 1; j < edges[e].N; j++) {
            int i = metric_graph_node_index(&edges[e], j);
            double x = j * edges[e].h;

            u_init[i] = exact_pde_solution(e, x, 0.0);
        }
    }
}


// Calculate continuous PDE errors and the CPU-GPU difference.
static int check_results(
    const Edge *edges,
    double t_f,
    const double *cpu_solution,
    const double *gpu_solution,
    SolutionErrors *errors
) {
    double max_cpu_error = 0.0;
    double max_gpu_error = 0.0;
    double max_difference = 0.0;

    for (int e = 0; e < NUM_EDGES; e++) {
        for (int j = 1; j < edges[e].N; j++) {
            int i = metric_graph_node_index(&edges[e], j);
            double x = j * edges[e].h;
            double exact = exact_pde_solution(e, x, t_f);

            double cpu_error = fabs(cpu_solution[i] - exact);
            double gpu_error = fabs(gpu_solution[i] - exact);
            double difference = fabs(cpu_solution[i] - gpu_solution[i]);

            if (!isfinite(cpu_error) || !isfinite(gpu_error) ||
                !isfinite(difference)) {
                fprintf(stderr, "Nonfinite solution at index %d\n", i);
                return EXIT_FAILURE;
            }

            // Keep the largest absolute error across all interior nodes.
            max_cpu_error = fmax(max_cpu_error, cpu_error);
            max_gpu_error = fmax(max_gpu_error, gpu_error);
            max_difference = fmax(max_difference, difference);
        }
    }

    errors->cpu_pde_error = max_cpu_error;
    errors->gpu_pde_error = max_gpu_error;
    errors->cpu_gpu_difference = max_difference;

    return EXIT_SUCCESS;
}


int main(int argc, char **argv) {
    // Print header for CSV output.
    if (argc == 2 && strcmp(argv[1], "--header") == 0) {
        print_header();
        return EXIT_SUCCESS;
    }

    if (argc < 5 || argc > 7) {
        fprintf(stderr, "Usage: %s N steps T run_id [snapshot_path] [save_every]\n", argv[0]);
        return EXIT_FAILURE;
    }

    int N = atoi(argv[1]);
    int steps = atoi(argv[2]);
    double T = atof(argv[3]);
    int run_id = atoi(argv[4]);
    const char *snapshot_path = argc >= 6 ? argv[5] : NULL;
    int save_every = argc == 7 ? atoi(argv[6]) : SAVE_EVERY;

    if (N < 3 || steps <= 0 || T < 0.0) {
        fprintf(stderr, "Require N >= 3, steps > 0, and T >= 0\n");
        return EXIT_FAILURE;
    }
    
    const double dt = T / steps;

    double *A, *U_0, *cpu_old, *cpu_new, 
          *cpu_k1, *cpu_k2, *cpu_k3, *cpu_k4, *cpu_stage, *gpu_result;
    double *A_d, *old_d, *new_d, *k1_d, *k2_d, *k3_d, *k4_d, *stage_d;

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

    for (int e = 0; e < NUM_EDGES; e++) {
        if (dt > 0.5 * edges[e].h * edges[e].h) {
            fprintf(stderr, "Time step exceeds desired stability limit\n");
            return EXIT_FAILURE;
        }
    }
    
    const int n = metric_graph_initialize_edges(edges, NUM_EDGES, 3);
    
    if (n != NUM_EDGES * (N - 1)) {
        fprintf(stderr, "Could not initialize graph for N=%d\n", N);
        return EXIT_FAILURE;
    }

    const size_t n_size = (size_t)n;

    const size_t vector_bytes = n_size * sizeof(double);
    const size_t matrix_bytes = n_size * n_size * sizeof(double);
    
    // ========================================================
    // CPU memory allocation
    // ========================================================
    A = allocate_host(matrix_bytes);
    U_0 = allocate_host(vector_bytes);
    cpu_old = allocate_host(vector_bytes);
    cpu_new = allocate_host(vector_bytes);
    cpu_k1 = allocate_host(vector_bytes);
    cpu_k2 = allocate_host(vector_bytes);
    cpu_k3 = allocate_host(vector_bytes);
    cpu_k4 = allocate_host(vector_bytes);
    cpu_stage = allocate_host(vector_bytes);
    gpu_result = allocate_host(vector_bytes);

    // ========================================================
    // Assemble matrix A and set initial condition
    // ========================================================
    // assemble matrix A and check for build failure
    if (reaction_diffusion_assemble_A(A, n, edges, NUM_EDGES) != 0) {
        fprintf(stderr, "Matrix assembly failed\n");
        return EXIT_FAILURE;
    }

    set_initial_condition(edges, U_0);
    memcpy(cpu_old, U_0, vector_bytes); // copy initial condition to CPU

    // ========================================================
    // GPU memory allocation and data transfer host -> device
    // ========================================================
    A_d = allocate_device(matrix_bytes);
    old_d = allocate_device(vector_bytes);
    new_d = allocate_device(vector_bytes);
    k1_d = allocate_device(vector_bytes);
    k2_d = allocate_device(vector_bytes);
    k3_d = allocate_device(vector_bytes);
    k4_d = allocate_device(vector_bytes);
    stage_d = allocate_device(vector_bytes);
    check_cuda(cudaMemcpy(A_d, A, matrix_bytes, cudaMemcpyHostToDevice), "Copy matrix to GPU");
    check_cuda(cudaMemcpy(old_d, U_0, vector_bytes, cudaMemcpyHostToDevice), "Copy initial condition to GPU");

    // ========================================================
    // CPU and GPU warmup: Single RK4 step
    // ========================================================
    rk4_step(A, n, dt, cpu_old, cpu_new, 
             NULL, NULL, NULL,
             cpu_k1, cpu_k2, cpu_k3, cpu_k4, cpu_stage);

    check_cuda(gpu_rk4_step(A_d, n, dt, old_d, new_d, 
                            NULL, NULL, NULL,
                            k1_d, k2_d, k3_d, k4_d, stage_d),
               "Launch GPU warmup");

    check_cuda(cudaDeviceSynchronize(), "Complete GPU warmup");

    // restore initial condition to CPU and GPU
    memcpy(cpu_old, U_0, vector_bytes);
    check_cuda(cudaMemcpy(old_d, U_0, vector_bytes, cudaMemcpyHostToDevice), "Restore GPU initial condition");

    // ========================================================
    // Run RK4 on CPU
    // ========================================================
    struct timespec cpu_start, cpu_end;
    
    // start CPU timer
    clock_gettime(CLOCK_MONOTONIC, &cpu_start);

    for (int step = 0; step < steps; step++) {
        rk4_step(A, n, dt, cpu_old, cpu_new,
                 NULL, NULL, NULL,
                 cpu_k1, cpu_k2, cpu_k3, cpu_k4, cpu_stage);

        double *temporary = cpu_old;
        cpu_old = cpu_new;
        cpu_new = temporary;
    }

    // stop CPU timer
    clock_gettime(CLOCK_MONOTONIC, &cpu_end);

    double cpu_ms = (cpu_end.tv_sec - cpu_start.tv_sec) * 1000.0
                  + (cpu_end.tv_nsec - cpu_start.tv_nsec) / 1000000.0;


    // ========================================================
    // Run RK4 on GPU
    // ========================================================
    struct timespec gpu_start, gpu_end;
    cudaEvent_t start_event, stop_event;
    check_cuda(cudaEventCreate(&start_event), "Create start event");
    check_cuda(cudaEventCreate(&stop_event), "Create stop event");

    clock_gettime(CLOCK_MONOTONIC, &gpu_start);

    check_cuda(cudaEventRecord(start_event), "Record start event");

    for (int step = 0; step < steps; step++) {
        check_cuda(gpu_rk4_step(A_d, n, dt, old_d, new_d,
                                NULL, NULL, NULL,
                                k1_d, k2_d, k3_d, k4_d, stage_d),
                "Launch GPU RK4 step");

        double *temporary = old_d;
        old_d = new_d;
        new_d = temporary;
    }

    check_cuda(cudaEventRecord(stop_event), "Record stop event");
    check_cuda(cudaEventSynchronize(stop_event), "Complete GPU run");

    clock_gettime(CLOCK_MONOTONIC, &gpu_end);

    double gpu_wall_ms =
        (gpu_end.tv_sec - gpu_start.tv_sec) * 1000.0 +
        (gpu_end.tv_nsec - gpu_start.tv_nsec) / 1000000.0;

    float gpu_event_ms = 0.0f;

    check_cuda(cudaEventElapsedTime(&gpu_event_ms, start_event, stop_event),
            "Measure GPU elapsed time");

    // Copy results after timing is complete.
    check_cuda(cudaMemcpy(gpu_result, old_d, vector_bytes, cudaMemcpyDeviceToHost), "Copy GPU solution to CPU");

    // ========================================================
    // Check numerical solutions (outside the timing measurements)
    // ========================================================
    SolutionErrors errors;
    int check_status = check_results(edges, T, cpu_old, gpu_result, &errors);

    if (check_status == EXIT_SUCCESS) {
        const double h = edges[0].h;
        printf("%d,%d,%d,%.17g,%.17g,%d,%.17g,%.6f,%.6f,%.6f,"
            "%.12g,%.12g,%.12g\n",
            run_id, N, n, h, T, steps, dt,
            cpu_ms, gpu_wall_ms, (double)gpu_event_ms,
            errors.cpu_pde_error,
            errors.gpu_pde_error,
            errors.cpu_gpu_difference);
    }

    // ========================================================
    // Save snapshots 
    // rerun only on GPU. Already checked that CPU and GPU agree
    // ========================================================
    if (snapshot_path != NULL && check_status == EXIT_SUCCESS) {

        FILE *output = fopen(snapshot_path, "w");
        if (output == NULL) {
            perror(snapshot_path);
            return EXIT_FAILURE;
        }

        // Reset GPU to the original initial condition.
        check_cuda(cudaMemcpy(old_d, U_0, vector_bytes, cudaMemcpyHostToDevice),
                   "Restore GPU initial condition for snapshots");

        fprintf(output, "method,N,h,dt,step,time,global_index,edge,local_node,x,u\n");
        for (int step = 0; step <= steps; step++) {

            if (step > 0) { // skip first step (have IC)
                check_cuda(gpu_rk4_step(A_d, n, dt, old_d, new_d,
                                    NULL, NULL, NULL,
                                    k1_d, k2_d, k3_d, k4_d, stage_d),
                        "Launch GPU RK4 step");

                double *temporary = old_d;
                old_d = new_d;
                new_d = temporary;
            }
            
            if (step % save_every == 0 || step == steps) {
                check_cuda(cudaMemcpy(gpu_result, old_d, vector_bytes, cudaMemcpyDeviceToHost), "Copy GPU snapshot to CPU");
                double time = step * dt;
                for (int e = 0; e < NUM_EDGES; e++) {
                    for (int j = 1; j < edges[e].N; j++) {
                        int index = metric_graph_node_index(&edges[e], j);
                        double x = j * edges[e].h;
                        fprintf(output, "GPU,%d,%.17g,%.17g,%d,%.17g,%d,%d,%d,%.17g,%.17g\n",
                                N, edges[e].h, dt, step, time, index, e, j, x, gpu_result[index]);
                    }
                }
            }
        }


        // Check the file once after all snapshots have been written.
        int file_error = ferror(output);
        if (fclose(output) != 0 || file_error) {
            fprintf(stderr, "Could not write %s\n", snapshot_path);
            return EXIT_FAILURE;
        }
    }

    // ========================================================
    // Free memory and CUDA events
    // ========================================================
    check_cuda(cudaEventDestroy(start_event), "Destroy start event");
    check_cuda(cudaEventDestroy(stop_event), "Destroy stop event");
    check_cuda(cudaFree(A_d), "Free GPU matrix");
    check_cuda(cudaFree(old_d), "Free GPU old vector");
    check_cuda(cudaFree(new_d), "Free GPU new vector");
    check_cuda(cudaFree(k1_d), "Free GPU k1");
    check_cuda(cudaFree(k2_d), "Free GPU k2");
    check_cuda(cudaFree(k3_d), "Free GPU k3");
    check_cuda(cudaFree(k4_d), "Free GPU k4");
    check_cuda(cudaFree(stage_d), "Free GPU stage");

    free(A);
    free(U_0);
    free(cpu_old);
    free(cpu_new);
    free(cpu_k1);
    free(cpu_k2);
    free(cpu_k3);
    free(cpu_k4);
    free(cpu_stage);
    free(gpu_result);

    return check_status;
}
