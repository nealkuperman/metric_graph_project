#include "../include/backward_euler.h"

#include <stddef.h>

void build_backward_euler_matrix(double *B, const double *A, int n, double dt) {
    // For backward Euler, the matrix B is given by 
    // B = I - dt * A
    // where I is the identity matrix and A is the matrix of the system.

    for (int row = 0; row < n; row++) {
        for (int col = 0; col < n; col++) {
            size_t index = (size_t)row * (size_t)n + (size_t)col;
            B[index] = (row == col ? 1.0 : 0.0) - dt * A[index];
        }
    }
}
