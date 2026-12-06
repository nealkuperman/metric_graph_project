#include <cuda_runtime.h>

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

extern "C" {
#include "metric_graph.h"
#include "reaction_diffusion_fd.h"
}
#include "rk4_gpu.h"

#define NUM_EDGES 3
#define DT_FACTOR 0.2
#define SAVE_EVERY 5
#define DEFAULT_ALPHA0 0.0
#define DEFAULT_ALPHA1 0.0
#define DEFAULT_ALPHA2 0.0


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

// The chosen edge starts with a bump with integral area of one. 
// IC = 8/3 * sin^4(pi * x)
static void set_initial_condition(const Edge *edges, double *u, int initial_edge) {
    const double pi = acos(-1.0);
    for (int e = 0; e < NUM_EDGES; e++) {
        for (int j = 1; j < edges[e].N; j++) {
            int index = metric_graph_node_index(&edges[e], j);
            double x = j * edges[e].h;
            double bump = sin(pi * x);

            if (e == initial_edge) {
                u[index] = (8.0 / 3.0) * bump * bump * bump * bump;
            } else {
                u[index] = 0.0;
            }
        }
    }
}

/* Reconstruct the two eliminated vertex values using Kirchhoff's stencil.
 * All three edges are oriented from vertex 0 to vertex 1. */
static double vertex_value(const Edge *edges, const double *u, int endpoint) {
    double numerator = 0.0, weight_sum = 0.0;
    for (int e = 0; e < NUM_EDGES; e++) {
        const Edge *edge = &edges[e];
        int near = endpoint == 0 ? 1 : edge->N - 1;
        int next = endpoint == 0 ? 2 : edge->N - 2;
        double weight = edge->d / edge->h;
        numerator += weight * (4.0 * u[metric_graph_node_index(edge, near)]
                              - u[metric_graph_node_index(edge, next)]);
        weight_sum += weight;
    }
    return numerator / (3.0 * weight_sum);
}

static int write_snapshot(FILE *file, const Edge *edges, const double *u,
                          int step, double dt, int initial_edge) {
    double left = vertex_value(edges, u, 0);
    double right = vertex_value(edges, u, 1);
    for (int e = 0; e < NUM_EDGES; e++) {
        const Edge *edge = &edges[e];
        for (int j = 0; j <= edge->N; j++) {
            double value = j == 0 ? left : j == edge->N ? right
                         : u[metric_graph_node_index(edge, j)];
            if (!isfinite(value)) return 0;
            if (fprintf(file, "%.17g,%.17g,%.17g,%d,%d,%.17g,%d,%.17g,%d,%d,%.17g,%.17g,%.17g,%.17g\n",
                        edges[0].d, edges[1].d, edges[2].d,
                        initial_edge, edge->N, dt, step, step * dt,
                        e, j, j * edge->h, edge->d, edge->alpha, value) < 0) {
                return 0;
            }
        }
    }
    return 1;
}

int main(int argc, char **argv) {
    if (argc < 7 || argc > 12) {
        fprintf(stderr, "Usage: %s N d0 d1 d2 T initial_edge [output.csv [save_every]]\n"
                        "   or: %s N d0 d1 d2 T initial_edge alpha0 alpha1 alpha2 [output.csv [save_every]]\n"
                        "initial_edge is 0, 1, or 2 (zero-based).\n", argv[0], argv[0]);
        return EXIT_FAILURE;
    }

    int N = atoi(argv[1]);
    double diffusion[NUM_EDGES] = {atof(argv[2]), atof(argv[3]), atof(argv[4])};
    double T = atof(argv[5]);
    int initial_edge = atoi(argv[6]);
    double alphas[NUM_EDGES] = {DEFAULT_ALPHA0, DEFAULT_ALPHA1, DEFAULT_ALPHA2};
    const char *snapshot_path = NULL;
    int save_every = SAVE_EVERY;

    if (argc >= 7 && argc <= 9) {
        if (argc >= 8) snapshot_path = argv[7];
        if (argc == 9) save_every = atoi(argv[8]);
    } else if (argc >= 10 && argc <= 12) {
        for (int e = 0; e < NUM_EDGES; e++) alphas[e] = atof(argv[7 + e]);
        if (argc >= 11) snapshot_path = argv[10];
        if (argc == 12) save_every = atoi(argv[11]);
    }

    if (N < 3 || T <= 0.0 ||
        initial_edge < 0 || initial_edge >= NUM_EDGES ||
        save_every <= 0) {
        fprintf(stderr, "Require N >= 3, T > 0, initial_edge in 0..2, and save_every > 0\n");
        return EXIT_FAILURE;
    }

    // for (int e = 0; e < NUM_EDGES; e++) {
    //     if (!isfinite(diffusion[e]) || diffusion[e] <= 0.0) {
    //         fprintf(stderr, "Require positive finite diffusion coefficients\n");
    //         return EXIT_FAILURE;
    //     }
    //     if (!isfinite(alphas[e])) {
    //         fprintf(stderr, "Require finite alpha values\n");
    //         return EXIT_FAILURE;
    //     }
    // }

    /* 1. Set up the graph and the edge coefficients. */
    Edge edges[NUM_EDGES] = {};
    for (int e = 0; e < NUM_EDGES; e++) {
        edges[e].edge_id = e;
        edges[e].start_node = 0;
        edges[e].end_node = 1;
        edges[e].length = 1.0;
        edges[e].d = diffusion[e];
        edges[e].alpha = alphas[e];
        edges[e].h = 1.0 / N;
    }

    int n = metric_graph_initialize_edges(edges, NUM_EDGES, 3);
    if (n != NUM_EDGES * (N - 1)) {
        fprintf(stderr, "Could not initialize graph for N=%d\n", N);
        return EXIT_FAILURE;
    }

    /* Choose a conservative RK4 step-size estimate. 
       On edge e, diffusion scales as d_e/h_e^2 and reaction as |alpha_e|, so require
                    dt <= 0.2 / max_e(d_e/h_e^2 + |alpha_e|).
       Round T/dt_limit up to get an integer step count, then set dt = T/steps.
       Require at least two steps. save_every controls output, not dt.
    */
    double dt_limit = INFINITY;
    for (int e = 0; e < NUM_EDGES; e++) {
        double rate = edges[e].d / (edges[e].h * edges[e].h) + fabs(edges[e].alpha);
        dt_limit = fmin(dt_limit, DT_FACTOR / rate);
    }

    double steps_tmp = ceil(T / dt_limit);
    if (!isfinite(steps_tmp) || steps_tmp > INT_MAX) {
        fprintf(stderr, "Requested time step count is too large\n");
        return EXIT_FAILURE;
    } else if (steps_tmp < 2.0) {
        fprintf(stderr, "Run would use only one RK4 step; increase T or lower DT_FACTOR\n");
        return EXIT_FAILURE;
    }

    int steps = (int)steps_tmp;

    double dt = T / steps;
    if (!(dt > 0.0)) {
        fprintf(stderr, "Time step is negative\n");
        return EXIT_FAILURE;
    }

    // Assemble A once on the CPU and initialize the solution.
    size_t n_size = (size_t)n;
    if (n_size > SIZE_MAX / sizeof(double) / n_size) {
        fprintf(stderr, "Matrix size is too large\n");
        return EXIT_FAILURE;
    }

    size_t vector_bytes = n_size * sizeof(double);
    size_t matrix_bytes = n_size * n_size * sizeof(double);
    double *A = allocate_host(matrix_bytes);
    double *u = allocate_host(vector_bytes);
    
    if (reaction_diffusion_assemble_A(A, n, edges, NUM_EDGES) != 0) {
        fprintf(stderr, "Matrix assembly failed\n");
        free(A);
        free(u);
        return EXIT_FAILURE;
    }
    set_initial_condition(edges, u, initial_edge);

    // Allocate GPU memory; A and RK4 work arrays are reused. */
    double *A_d = allocate_device(matrix_bytes);
    double *old_d = allocate_device(vector_bytes);
    double *new_d = allocate_device(vector_bytes);
    double *k1_d = allocate_device(vector_bytes);
    double *k2_d = allocate_device(vector_bytes);
    double *k3_d = allocate_device(vector_bytes);
    double *k4_d = allocate_device(vector_bytes);
    double *stage_d = allocate_device(vector_bytes);
    check_cuda(cudaMemcpy(A_d, A, matrix_bytes, cudaMemcpyHostToDevice), "Copy A");
    check_cuda(cudaMemcpy(old_d, u, vector_bytes, cudaMemcpyHostToDevice), "Copy initial condition");

    /* 5. Evolve on the GPU, writing snapshots only when requested. */
    FILE *output = NULL;
    int success = 1;
    if (snapshot_path != NULL) {
        output = fopen(snapshot_path, "w");
        if (output == NULL) {
            perror(snapshot_path);
            success = 0;
        } else {
            success = fprintf(output, "d0,d1,d2,initial_edge,N,dt,step,time,edge,local_node,x,d,alpha,u\n") >= 0
                   && write_snapshot(output, edges, u, 0, dt, initial_edge);
        }
    }

    for (int step = 0; success && step < steps; step++) {
        check_cuda(gpu_rk4_step(A_d, n, dt, old_d, new_d,
                                NULL, NULL, NULL,
                                k1_d, k2_d, k3_d, k4_d, stage_d), "RK4 step");
        double *temporary = old_d;
        old_d = new_d;
        new_d = temporary;

        if (output != NULL && ((step + 1) % save_every == 0 || step + 1 == steps)) {
            check_cuda(cudaDeviceSynchronize(), "Complete RK4 steps");
            check_cuda(cudaMemcpy(u, old_d, vector_bytes, cudaMemcpyDeviceToHost), "Copy snapshot");
            success = write_snapshot(output, edges, u, step + 1, dt, initial_edge);
        }
    }

    if (success && output == NULL) {
        check_cuda(cudaDeviceSynchronize(), "Complete RK4 steps");
        check_cuda(cudaMemcpy(u, old_d, vector_bytes, cudaMemcpyDeviceToHost), "Copy final solution");
        for (int i = 0; i < n; i++) {
            if (!isfinite(u[i])) success = 0;
        }
    }

    if (output != NULL && fclose(output) != 0) success = 0;

    /* 6. Release device memory. */
    check_cuda(cudaFree(A_d), "Free A");
    check_cuda(cudaFree(old_d), "Free old solution");
    check_cuda(cudaFree(new_d), "Free new solution");
    check_cuda(cudaFree(k1_d), "Free k1");
    check_cuda(cudaFree(k2_d), "Free k2");
    check_cuda(cudaFree(k3_d), "Free k3");
    check_cuda(cudaFree(k4_d), "Free k4");
    check_cuda(cudaFree(stage_d), "Free stage");
    free(A);
    free(u);

    if (!success) {
        fprintf(stderr, "Experiment failed: output error or nonfinite solution\n");
        return EXIT_FAILURE;
    }
    printf("N=%d, n=%d, d=(%g,%g,%g), initial_edge=%d, T=%g, dt=%g, steps=%d\n",
           N, n, diffusion[0], diffusion[1], diffusion[2], initial_edge, T, dt, steps);
    if (snapshot_path != NULL) {
        printf("Saved initial state, every %d steps, and final state to %s\n",
               save_every, snapshot_path);
    }
    return EXIT_SUCCESS;
}
