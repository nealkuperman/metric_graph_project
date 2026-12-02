#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "metric_graph.h"
#include "reaction_diffusion_fd.h"
#include "rk4.h"
#include "backward_euler.h"
#include "lu_factorization.h"
#include "lu_solve.h"

#define NUM_EDGES 3
#define INTERVALS_PER_EDGE 6
#define NUM_STEPS 100
#define SAVE_EVERY 5
#define DT 0.005

/* The sine coefficients sum to zero, satisfying initial Kirchhoff flux. */
static double initial_value(int edge, double x) {
    const double pi = acos(-1.0);
    const double sine_coefficient[NUM_EDGES] = {1.0, -1.0, 0.0};
    return cos(pi * x) + sine_coefficient[edge] * sin(2.0 * pi * x);
}

static int write_snapshot(FILE *file, const char *method, int step,
                          const Edge *edges, const double *u) {
    double time = step * DT;
    for (int e = 0; e < NUM_EDGES; e++) {
        for (int j = 1; j < edges[e].N; j++) {
            int index = metric_graph_node_index(&edges[e], j);
            double x = j * edges[e].h;
            if (fprintf(file, "%s,%d,%.17g,%d,%d,%d,%.17g,%.17g\n",
                        method, step, time, index, e, j, x, u[index]) < 0) {
                return -1;
            }
        }
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc > 2) {
        fprintf(stderr, "Usage: %s [output.csv]\n", argv[0]);
        return 1;
    }
    const char *output_path = argc == 2 ? argv[1] : "rk4_vs_backward_euler.csv";


    // ========================================================
    // initialization of the graph edges
    // ========================================================
    Edge edges[NUM_EDGES] = {0};
    for (int e = 0; e < NUM_EDGES; e++) {
        edges[e].edge_id = e;
        edges[e].start_node = 0;
        edges[e].end_node = 1;
        edges[e].length = 1.0;
        edges[e].d = 1.0;
        edges[e].alpha = 2.0;
        edges[e].h = 1.0 / INTERVALS_PER_EDGE;
    }
    int n = metric_graph_initialize_edges(edges, NUM_EDGES, 3);
    if (n != NUM_EDGES * (INTERVALS_PER_EDGE - 1)) {
        fprintf(stderr, "Graph initialization failed\n");
        return 1;
    }

    // ========================================================
    // Vbl def and memory allocation
    // ========================================================
    size_t matrix_entries = (size_t)n * (size_t)n;
    double *A = malloc(matrix_entries * sizeof(*A));
    double *B = malloc(matrix_entries * sizeof(*B));
    double *rk4_old = malloc((size_t)n * sizeof(*rk4_old));
    double *rk4_new = malloc((size_t)n * sizeof(*rk4_new));
    double *be_old = malloc((size_t)n * sizeof(*be_old));
    double *be_new = malloc((size_t)n * sizeof(*be_new));
    double *k1 = malloc((size_t)n * sizeof(*k1));
    double *k2 = malloc((size_t)n * sizeof(*k2));
    double *k3 = malloc((size_t)n * sizeof(*k3));
    double *k4 = malloc((size_t)n * sizeof(*k4));
    double *u_stage = malloc((size_t)n * sizeof(*u_stage));
    LUResult factor = {0};
    FILE *output = NULL;
    int failed = 1;

    if (A == NULL || B == NULL || rk4_old == NULL || rk4_new == NULL ||
        be_old == NULL || be_new == NULL || k1 == NULL || k2 == NULL ||
        k3 == NULL || k4 == NULL || u_stage == NULL) {
        fprintf(stderr, "Memory allocation failed\n");
        goto cleanup;
    }
    
    // ========================================================
    // Matrix assembly (A and B) and initial LU factorization
    // ========================================================

    // initialization of the matrices and LU factorization
    int A_assembly_success = reaction_diffusion_assemble_A(A, n, edges, NUM_EDGES);
    if (A_assembly_success != 0) {
        fprintf(stderr, "Spatial matrix assembly failed\n");
        goto cleanup;
    }

    int PLU_init_success = initLUResult(&factor, n);
    if (PLU_init_success != 0) {
        fprintf(stderr, "LU initialization failed\n");
        goto cleanup;
    }

    // build initial B matrix for backward Euler (B = I - dt * A)
    build_backward_euler_matrix(B, A, n, DT);

    int PLU_factorization_success = PLUFactorization(B, n, &factor);
    if (PLU_factorization_success != 0) {
        fprintf(stderr, "Backward Euler factorization failed\n");
        goto cleanup;
    }

    // ========================================================
    // Build U_0, rk4_old and be_old, for RK4 and BE methods
    // using the initial value function
    // ========================================================
    for (int e = 0; e < NUM_EDGES; e++) {
        for (int j = 1; j < edges[e].N; j++) {
            int index = metric_graph_node_index(&edges[e], j);
            double value = initial_value(e, j * edges[e].h);
            rk4_old[index] = value;
            be_old[index] = value;
        }
    }

    // ========================================================
    // Open output file and write initial snapshot
    // ========================================================
    output = fopen(output_path, "w");
    if (output == NULL) {
        perror(output_path);
        goto cleanup;
    }
    if (fprintf(output, "method,step,time,global_index,edge,local_node,x,u\n") < 0 ||
        write_snapshot(output, "RK4", 0, edges, rk4_old) != 0 ||
        write_snapshot(output, "BackwardEuler", 0, edges, be_old) != 0) {
        fprintf(stderr, "Could not write initial snapshot\n");
        goto cleanup;
    }

    // ========================================================
    // Time integration loop
    // ========================================================
    for (int step = 1; step <= NUM_STEPS; step++) {
        rk4_step(A, n, DT, rk4_old, rk4_new,
                 NULL, NULL, NULL,
                 k1, k2, k3, k4, u_stage);
        if (LUSolve(&factor, be_old, be_new) != 0) {
            fprintf(stderr, "Backward Euler solve failed at step %d\n", step);
            goto cleanup;
        }
        for (int i = 0; i < n; i++) {
            if (!isfinite(rk4_new[i]) || !isfinite(be_new[i])) {
                fprintf(stderr, "Nonfinite result at step %d, node %d\n", step, i);
                goto cleanup;
            }
        }

        double *temporary = rk4_old;
        rk4_old = rk4_new;
        rk4_new = temporary;
        temporary = be_old;
        be_old = be_new;
        be_new = temporary;

        if (step % SAVE_EVERY == 0) {
            if (write_snapshot(output, "RK4", step, edges, rk4_old) != 0 ||
                write_snapshot(output, "BackwardEuler", step, edges, be_old) != 0) {
                fprintf(stderr, "Could not write snapshot at step %d\n", step);
                goto cleanup;
            }
        }
    }
    if (fclose(output) != 0) {
        perror(output_path);
        output = NULL;
        goto cleanup;
    }
    output = NULL;
    printf("Saved %d snapshots per method to %s\n",
           1 + NUM_STEPS / SAVE_EVERY, output_path);
    failed = 0;

cleanup:
    if (output != NULL) {
        fclose(output);
    }
    free(factor.L);
    free(factor.U);
    free(factor.P);
    free(A);
    free(B);
    free(rk4_old);
    free(rk4_new);
    free(be_old);
    free(be_new);
    free(k1);
    free(k2);
    free(k3);
    free(k4);
    free(u_stage);
    return failed;
}
