#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "../include/metric_graph.h"
#include "../include/backward_euler.h"
#include "../models/reaction_diffusion_fd.h"
#include "../include/lu_factorization.h"
#include "../include/lu_solve.h"

#define NUM_EDGES 3
#define NUM_NODES 6

/* B = I - 0.1 A when d=1, alpha=2, and every edge has N=3. */
static const double expected_B[NUM_NODES * NUM_NODES] = {
     2.2, -0.8, -0.4,  0.1, -0.4,  0.1,
    -0.8,  2.2,  0.1, -0.4,  0.1, -0.4,
    -0.4,  0.1,  2.2, -0.8, -0.4,  0.1,
     0.1, -0.4, -0.8,  2.2,  0.1, -0.4,
    -0.4,  0.1, -0.4,  0.1,  2.2, -0.8,
     0.1, -0.4,  0.1, -0.4, -0.8,  2.2
};

static void free_factorization(LUResult *factor) {
    free(factor->L);
    free(factor->U);
    free(factor->P);
}

int main(void) {
    Edge edges[NUM_EDGES] = {
        {.edge_id = 0, .start_node = 0, .end_node = 1, .length = 1.0, .d = 1.0, .alpha = 2.0, .h = 1.0 / 3.0},
        {.edge_id = 1, .start_node = 0, .end_node = 1, .length = 1.0, .d = 1.0, .alpha = 2.0, .h = 1.0 / 3.0},
        {.edge_id = 2, .start_node = 0, .end_node = 1, .length = 1.0, .d = 1.0, .alpha = 2.0, .h = 1.0 / 3.0}
    };
    int n = metric_graph_initialize_edges(edges, NUM_EDGES, 3);
    if (n != NUM_NODES) {
        fprintf(stderr, "Expected %d unknowns, got %d\n", NUM_NODES, n);
        return 1;
    }

    double A[NUM_NODES * NUM_NODES];
    double B[NUM_NODES * NUM_NODES];
    const double dt = 0.1;
    if (reaction_diffusion_assemble_A(A, n, edges, NUM_EDGES) != 0) {
        fprintf(stderr, "Spatial matrix assembly failed\n");
        return 1;
    }
    build_backward_euler_matrix(B, A, n, dt);

    for (int row = 0; row < n; row++) {
        for (int col = 0; col < n; col++) {
            double actual = B[row * n + col];
            double expected = expected_B[row * n + col];
            if (fabs(actual - expected) > 1e-12) {
                fprintf(stderr, "B[%d,%d]: expected %.12g, got %.12g\n",
                        row, col, expected, actual);
                return 1;
            }
        }
    }

    /*
     * For v = (1,-1,1,-1,1,-1), this B satisfies Bv = 2v.
     * Each backward Euler step therefore halves this nonconstant state.
     */
    double u_old[NUM_NODES] = {1, -1, 1, -1, 1, -1};
    double u_new[NUM_NODES] = {0};
    LUResult factor = {0};
    if (initLUResult(&factor, n) != 0) {
        return 1;
    }
    if (PLUFactorization(B, n, &factor) != 0) {
        fprintf(stderr, "Backward Euler factorization failed\n");
        free_factorization(&factor);
        return 1;
    }

    double expected_scale = 1.0;
    for (int step = 1; step <= 20; step++) {
        if (LUSolve(&factor, u_old, u_new) != 0) {
            fprintf(stderr, "Backward Euler solve failed at step %d\n", step);
            free_factorization(&factor);
            return 1;
        }

        expected_scale *= 0.5;
        for (int i = 0; i < n; i++) {
            double expected = (i % 2 == 0 ? 1.0 : -1.0) * expected_scale;
            if (fabs(u_new[i] - expected) > 1e-12) {
                fprintf(stderr, "Step %d, node %d: expected %.12g, got %.12g\n",
                        step, i, expected, u_new[i]);
                free_factorization(&factor);
                return 1;
            }
            u_old[i] = u_new[i];
        }
    }

    free_factorization(&factor);
    puts("Backward Euler matrix and 20-step solve passed");
    return 0;
}
