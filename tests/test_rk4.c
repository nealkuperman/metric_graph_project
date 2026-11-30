#include <math.h>
#include <stdio.h>

#include "metric_graph.h"
#include "reaction_diffusion_fd.h"
#include "rk4.h"

#define NUM_EDGES 3
#define NUM_NODES 6

/* Evaluate U' = A U. The source is zero in this test. */
static void apply_A(const double *A, const double *u, double *derivative) {
    for (int row = 0; row < NUM_NODES; row++) {
        double sum = 0.0;
        for (int col = 0; col < NUM_NODES; col++) {
            sum += A[row * NUM_NODES + col] * u[col];
        }
        derivative[row] = sum;
    }
}

static int check_time_convergence(const double *A, const double *profile) {
    const int step_counts[] = {2, 4, 8, 16};
    const double final_time = 0.1;
    const double exact_scale = exp(-10.0 * final_time);
    double previous_error = 0.0;

    for (int case_index = 0; case_index < 4; case_index++) {
        int steps = step_counts[case_index];
        double dt = final_time / steps;
        double u_old[NUM_NODES], u_new[NUM_NODES];
        double k1[NUM_NODES], k2[NUM_NODES], k3[NUM_NODES];
        double k4[NUM_NODES], u_stage[NUM_NODES];
        double error = 0.0;

        for (int i = 0; i < NUM_NODES; i++) {
            u_old[i] = profile[i];
        }
        for (int step = 0; step < steps; step++) {
            rk4_step(A, NUM_NODES, dt, u_old, u_new,
                    NULL, NULL, NULL,
                     k1, k2, k3, k4, u_stage);
            for (int i = 0; i < NUM_NODES; i++) {
                u_old[i] = u_new[i];
            }
        }

        for (int i = 0; i < NUM_NODES; i++) {
            double difference = fabs(u_old[i] - exact_scale * profile[i]);
            if (!isfinite(difference)) {
                fprintf(stderr, "Nonfinite RK4 error with %d steps\n", steps);
                return 1;
            }
            if (difference > error) {
                error = difference;
            }
        }
        if (error <= 0.0) {
            fprintf(stderr, "Expected nonzero RK4 error with %d steps\n", steps);
            return 1;
        }
        printf("%d steps: max error = %.8g\n", steps, error);

        if (case_index > 0) {
            double ratio = previous_error / error;
            printf("  error reduction = %.3f\n", ratio);
            if (ratio < 15.0 || ratio > 22.0) {
                fprintf(stderr, "Expected roughly fourth-order time convergence\n");
                return 1;
            }
        }
        previous_error = error;
    }
    return 0;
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
    if (reaction_diffusion_assemble_A(A, n, edges, NUM_EDGES) != 0) {
        fprintf(stderr, "Spatial matrix assembly failed\n");
        return 1;
    }

    /* This nonconstant graph profile satisfies A v = -10 v. */
    const double profile[NUM_NODES] = {1, -1, 1, -1, 1, -1};
    double derivative[NUM_NODES];
    apply_A(A, profile, derivative);
    for (int i = 0; i < NUM_NODES; i++) {
        if (fabs(derivative[i] + 10.0 * profile[i]) > 1e-12) {
            fprintf(stderr, "A v is not -10 v at node %d\n", i);
            return 1;
        }
    }

    /*
     * For dt=0.1, z=dt*(-10)=-1. RK4 multiplies this eigenmode by
     * R(z)=1+z+z^2/2+z^3/6+z^4/24=3/8 at each step.
     */
    double u_old[NUM_NODES], u_new[NUM_NODES];
    double k1[NUM_NODES], k2[NUM_NODES], k3[NUM_NODES];
    double k4[NUM_NODES], u_stage[NUM_NODES];
    for (int i = 0; i < NUM_NODES; i++) {
        u_old[i] = profile[i];
    }
    double expected_scale = 1.0;
    for (int step = 1; step <= 20; step++) {
        rk4_step(A, NUM_NODES, 0.1, u_old, u_new,
                NULL, NULL, NULL,
                 k1, k2, k3, k4, u_stage);
                 
        expected_scale *= 3.0 / 8.0;
        for (int i = 0; i < NUM_NODES; i++) {
            double expected = expected_scale * profile[i];
            if (fabs(u_new[i] - expected) > 1e-12) {
                fprintf(stderr, "Step %d, node %d: expected %.12g, got %.12g\n",
                        step, i, expected, u_new[i]);
                return 1;
            }
            u_old[i] = u_new[i];
        }
    }

    if (check_time_convergence(A, profile) != 0) {
        return 1;
    }
    puts("RK4 20-step and fourth-order time convergence tests passed");
    return 0;
}
