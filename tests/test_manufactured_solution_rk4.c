#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "metric_graph.h"
#include "reaction_diffusion_fd.h"
#include "rk4.h"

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

static void pop_source_vector(double *g, const Edge *edges, double t) {
    for (int e = 0; e < NUM_EDGES; e++) {
        for (int j = 1; j < edges[e].N; j++) {
            int i = metric_graph_node_index(&edges[e], j);
            double x = j * edges[e].h;
            g[i] = source(e, x, t);
        }
    }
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

    double *u_old = malloc((size_t)n * sizeof(*u_old));
    double *u_new = malloc((size_t)n * sizeof(*u_new));

    double *k1 = malloc((size_t)n * sizeof(*k1));
    double *k2 = malloc((size_t)n * sizeof(*k2));
    double *k3 = malloc((size_t)n * sizeof(*k3));
    double *k4 = malloc((size_t)n * sizeof(*k4));
    double *u_stage = malloc((size_t)n * sizeof(*u_stage));

    double *g_start = malloc((size_t)n * sizeof(*g_start));
    double *g_mid = malloc((size_t)n * sizeof(*g_mid));
    double *g_end = malloc((size_t)n * sizeof(*g_end));

    int failed = 1;

    if (A == NULL || u_old == NULL || u_new == NULL ||
        k1 == NULL || k2 == NULL || k3 == NULL || k4 == NULL ||
        u_stage == NULL || g_start == NULL ||
        g_mid == NULL || g_end == NULL) {
        fprintf(stderr, "Allocation failed for %d intervals\n", intervals);
        goto cleanup;
    }


    const double final_time = 0.1;
    int steps = intervals * intervals; // double # intervals, 4x decrease in dt
    double dt = final_time / steps;

    if (reaction_diffusion_assemble_A(A, n, edges, NUM_EDGES) != 0) {
        fprintf(stderr, "Spatial assembly failed for %d intervals\n", intervals);
        goto cleanup;
    }

    // intialize at t=0
    for (int e = 0; e < NUM_EDGES; e++) {
        for (int j = 1; j < edges[e].N; j++) {
            int i = metric_graph_node_index(&edges[e], j);
            double x = j * edges[e].h;
            u_old[i] = exact_solution(e, x, 0.0);
        }
    }

    for (int step = 1; step <= steps; step++) {
        // time of u_old, i.e. t_{n-1}
        // advancing from t_{n-1} to t_n
        double t = (step - 1) * dt; 

        pop_source_vector(g_start, edges, t);
        pop_source_vector(g_mid, edges, t + 0.5 * dt);
        pop_source_vector(g_end, edges, t + dt);

        rk4_step(A, n, dt, u_old, u_new,
                 g_start, g_mid, g_end,
                 k1, k2, k3, k4, u_stage);

        double *temporary = u_old;  // Save the address of the old vector.
        u_old = u_new;              // The new vector is now the current solution.
        u_new = temporary;          // Reuse the old vector for the next output.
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
    free(A);
    free(u_old);
    free(u_new);
    free(k1);
    free(k2);
    free(k3);
    free(k4);
    free(u_stage);
    free(g_start);
    free(g_mid);
    free(g_end);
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
