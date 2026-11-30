#include "lu_solve.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

int LUSolve(const LUResult *result, const double *b, double *x) {
    
    if (result == NULL || b == NULL || x == NULL ||
        result->L == NULL || result->U == NULL ||
        result->P == NULL || result->n <= 0) {
        fprintf(stderr, "Error: Invalid input to LUSolve\n");
        return -1;
    }

    int n = result->n;
    double *y = malloc(n * sizeof(double));

    if (y == NULL) {
        fprintf(stderr, "Error: Memory allocation failed\n");
        return -1;
    }

    // Forward substitution: L*y = P*b
    for (int i = 0; i < n; i++) {
        double sum = b[result->P[i]];

        for (int j = 0; j < i; j++) {
            sum -= result->L[i*n + j] * y[j];
        }

        // L has unit diagonal in Doolittle's algorithm
        y[i] = sum;
    }

    // Backward substitution: U*x = y
    for (int i = n - 1; i >= 0; i--) {
        double sum = y[i];

        for (int j = i + 1; j < n; j++) {
            sum -= result->U[i*n + j] * x[j];
        }

        double diag = result->U[i*n + i];

        if (fabs(diag) < 1e-10) {
            fprintf(stderr, "Error: Zero diagonal element, U[%d][%d] in LUSolve\n", i, i);
            free(y);
            return -1;
        }

        x[i] = sum / diag;
    }

    free(y);
    return 0;
}