#ifndef BACKWARD_EULER_H
#define BACKWARD_EULER_H

/*
 * Fill the row-major matrix B = I - dt*A for an n-by-n spatial operator A.
 * The caller provides storage for n*n doubles in B; n and dt are positive.
 */
void build_backward_euler_matrix(double *B, const double *A, int n, double dt);

#endif
