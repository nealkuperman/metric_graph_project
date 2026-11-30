#include "rk4.h"

#include <stddef.h>

static void apply_A_with_forcing(const double *A, int n,
                                 const double *u, const double *g,
                                 double *result) {
    for (int row = 0; row < n; row++) {
        double sum = 0.0;
        size_t row_start = (size_t)row * (size_t)n;

        for (int col = 0; col < n; col++) {
            sum += A[row_start + (size_t)col] * u[col];
        }

        result[row] = sum + (g == NULL ? 0.0 : g[row]);
    }
}

void rk4_step(const double *A, int n, double dt,
              const double *u_old, double *u_new,
              const double *g_start, const double *g_mid, const double *g_end,
              double *k1, double *k2, double *k3, double *k4,
              double *u_stage) {
    /* k1 = A*u_old + g(t) */
    apply_A_with_forcing(A, n, u_old, g_start, k1);

    for (int i = 0; i < n; i++) {
        u_stage[i] = u_old[i] + 0.5 * dt * k1[i];
    }

    /* k2 = A*u_stage + g(t + dt/2) */
    apply_A_with_forcing(A, n, u_stage, g_mid, k2);

    for (int i = 0; i < n; i++) {
        u_stage[i] = u_old[i] + 0.5 * dt * k2[i];
    }

    /* k3 uses the same forcing time as k2. */
    apply_A_with_forcing(A, n, u_stage, g_mid, k3);

    for (int i = 0; i < n; i++) {
        u_stage[i] = u_old[i] + dt * k3[i];
    }

    /* k4 = A*u_stage + g(t + dt) */
    apply_A_with_forcing(A, n, u_stage, g_end, k4);

    for (int i = 0; i < n; i++) {
        u_new[i] = u_old[i] + dt *
            (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]) / 6.0;
    }
}

// static void apply_A(const double *A, int n, const double *u, double *result) {
//     for (int row = 0; row < n; row++) {
//         double sum = 0.0;
//         size_t row_start = (size_t)row * (size_t)n;
//         for (int col = 0; col < n; col++) {
//             sum += A[row_start + (size_t)col] * u[col];
//         }
//         result[row] = sum;
//     }
// }

// void rk4_step(const double *A, int n, double dt,
//               const double *u_old, double *u_new,
//               double *k1, double *k2, double *k3, double *k4,
//               double *u_stage) {
//     apply_A(A, n, u_old, k1);

//     for (int i = 0; i < n; i++) {
//         u_stage[i] = u_old[i] + 0.5 * dt * k1[i];
//     }
//     apply_A(A, n, u_stage, k2);

//     for (int i = 0; i < n; i++) {
//         u_stage[i] = u_old[i] + 0.5 * dt * k2[i];
//     }
//     apply_A(A, n, u_stage, k3);

//     for (int i = 0; i < n; i++) {
//         u_stage[i] = u_old[i] + dt * k3[i];
//     }
//     apply_A(A, n, u_stage, k4);

//     for (int i = 0; i < n; i++) {
//         u_new[i] = u_old[i] + dt *
//             (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]) / 6.0;
//     }
// }
