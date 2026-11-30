#ifndef RK4_H
#define RK4_H

/*
 * One classical RK4 step for U' = A U (no source).
 * A is an n-by-n row-major matrix. u_old and u_new are distinct arrays
 * of n doubles. k1, k2, k3, k4, and u_stage are five separate
 * caller-owned arrays of n doubles, reused across time steps.
 * The caller chooses a stable positive dt.
 */
void rk4_step(const double *A, int n, double dt,
              const double *u_old, double *u_new,
              const double *g_start, const double *g_mid, const double *g_end,
              double *k1, double *k2, double *k3, double *k4,
              double *u_stage);

#endif
