#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "metric_graph.h"
#include "reaction_diffusion_fd.h"
#include "backward_euler.h"
#include "lu_factorization.h"
#include "lu_solve.h"

#define NUM_EDGES 3

/* The sine coefficients sum to zero, so the Kirchhoff flux is zero. */
static const double sine_coefficient[NUM_EDGES] = {1.0, -1.0, 0.0};

static double exact_solution(int edge, double x, double t) {
    const double pi = acos(-1.0);
    return exp(-t) * (cos(pi * x) + sine_coefficient[edge] * sin(2.0 * pi * x));
}

/* g = u_t - u_xx - 2u for d=1 and alpha=2. */
static double source(int edge, double x, double t) {
    const double pi = acos(-1.0);
    return exp(-t) * ((pi * pi - 3.0) * cos(pi * x)
        + (4.0 * pi * pi - 3.0) * sine_coefficient[edge] * sin(2.0 * pi * x));
}

static int run_case(int intervals, double *max_error) {
    Edge edges[NUM_EDGES] = {0};
    for (int e = 0; e < NUM_EDGES; e++) {
        edges[e].edge_id = e;
        edges[e].start_node = 0;
        edges[e].end_node = 1;
        edges[e].length = 1.0;
        edges[e].d = 1.0;
        edges[e].alpha = 2.0;
        edges[e].h = 1.0 / intervals;
    }

    int n = metric_graph_initialize_edges(edges, NUM_EDGES, 3);
    if (n != NUM_EDGES * (intervals - 1)) {
        fprintf(stderr, "Failed to initialize grid with %d intervals\n", intervals);
        return 1;
    }

    size_t matrix_entries = (size_t)n * (size_t)n;
    double *A = malloc(matrix_entries * sizeof(*A));
    double *B = malloc(matrix_entries * sizeof(*B));
    double *u_old = malloc((size_t)n * sizeof(*u_old));
    double *u_new = malloc((size_t)n * sizeof(*u_new));
    double *rhs = malloc((size_t)n * sizeof(*rhs));
    LUResult factor = {0};
    int failed = 1;

    if (A == NULL || B == NULL || u_old == NULL || u_new == NULL || rhs == NULL) {
        fprintf(stderr, "Allocation failed for %d intervals\n", intervals);
        goto cleanup;
    }

    const double final_time = 0.1;
    int steps = intervals * intervals;
    double dt = final_time / steps;

    if (reaction_diffusion_assemble_A(A, n, edges, NUM_EDGES) != 0) {
        fprintf(stderr, "Spatial assembly failed for %d intervals\n", intervals);
        goto cleanup;
    }
    build_backward_euler_matrix(B, A, n, dt);
    if (initLUResult(&factor, n) != 0 || PLUFactorization(B, n, &factor) != 0) {
        fprintf(stderr, "Factorization failed for %d intervals\n", intervals);
        goto cleanup;
    }

    for (int e = 0; e < NUM_EDGES; e++) {
        for (int j = 1; j < edges[e].N; j++) {
            int i = metric_graph_node_index(&edges[e], j);
            double x = j * edges[e].h;
            u_old[i] = exact_solution(e, x, 0.0);
        }
    }

    for (int step = 1; step <= steps; step++) {
        double t = step * dt;
        for (int e = 0; e < NUM_EDGES; e++) {
            for (int j = 1; j < edges[e].N; j++) {
                int i = metric_graph_node_index(&edges[e], j);
                double x = j * edges[e].h;
                rhs[i] = u_old[i] + dt * source(e, x, t);
            }
        }
        if (LUSolve(&factor, rhs, u_new) != 0) {
            fprintf(stderr, "Solve failed at step %d for %d intervals\n", step, intervals);
            goto cleanup;
        }
        double *temporary = u_old;
        u_old = u_new;
        u_new = temporary;
    }

    *max_error = 0.0;
    for (int e = 0; e < NUM_EDGES; e++) {
        for (int j = 1; j < edges[e].N; j++) {
            int i = metric_graph_node_index(&edges[e], j);
            double x = j * edges[e].h;
            double error = fabs(u_old[i] - exact_solution(e, x, final_time));
            if (!isfinite(error)) {
                fprintf(stderr, "Nonfinite error for %d intervals\n", intervals);
                goto cleanup;
            }
            if (error > *max_error) {
                *max_error = error;
            }
        }
    }
    failed = 0;

cleanup:
    free(factor.L);
    free(factor.U);
    free(factor.P);
    free(A);
    free(B);
    free(u_old);
    free(u_new);
    free(rhs);
    return failed;
}

int main(void) {
    const int intervals[] = {6, 12, 24};
    double error[3];

    for (int k = 0; k < 3; k++) {
        if (run_case(intervals[k], &error[k]) != 0) {
            return 1;
        }
        printf("N=%d: max error = %.8g\n", intervals[k], error[k]);
        if (error[k] <= 0.0) {
            fprintf(stderr, "Expected a nonzero discretization error\n");
            return 1;
        }
    }

    for (int k = 0; k < 2; k++) {
        double ratio = error[k] / error[k + 1];
        printf("Refinement ratio %d -> %d: %.3f\n", intervals[k], intervals[k + 1], ratio);
        if (ratio < 3.0 || ratio > 5.0) {
            fprintf(stderr, "Expected roughly second-order convergence\n");
            return 1;
        }
    }

    puts("Manufactured-solution test passed");
    return 0;
}
