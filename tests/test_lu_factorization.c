#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "../include/lu_factorization.h"

void matmul(double *A, double *B, double *C, int n) {
    int i, j, k;
    for (i = 0; i < n; i++) {
        for (j = 0; j < n; j++) {
            for (k = 0; k < n; k++) {
                C[i * n + j] += A[i * n + k] * B[k * n + j];
            }
        }
    }
}

int test_LUFactorization() {
    double A[9] = {2, 5, 8,
                   5, 2, 2, 
                   7, 5, 6};

    double LU[9] = {0};   // important: start at 0 for all elements in LU

    int n = 3;
    LUResult result = {0};
    initLUResult(&result, n);
    LUFactorization(A, n, &result);

    matmul(result.L, result.U, LU, n);
    double max_err = 0.0;
    for (int i = 0; i < n * n; i++) {
        double err = fabs(A[i] - LU[i]);
        if (err > max_err) max_err = err;
    }
    
    printf("max |A - L*U| = %g\n", max_err);
    
    if (max_err > 1e-10) return -1;  // fail

    free(result.L);
    free(result.U);
    free(result.P);
    return 0;
}

int test_PLUFactorization() {
    double A[9] = {2, 5, 8,
                   5, 2, 2,
                   7, 5, 6};

    int n = 3;
    double LU[9] = {0};
    double PA[9] = {0};

    LUResult result = {0};

    if (initLUResult(&result, n) != 0) {
        return -1;
    }

    if (PLUFactorization(A, n, &result) != 0) {
        free(result.L);
        free(result.U);
        free(result.P);
        return -1;
    }

    // Compute L*U
    matmul(result.L, result.U, LU, n);

    // Compute P*A by reordering the rows of A
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            PA[i*n + j] = A[result.P[i]*n + j];
        }
    }

    // Compare P*A against L*U
    double max_err = 0.0;

    for (int i = 0; i < n*n; i++) {
        double err = fabs(PA[i] - LU[i]);
        if (err > max_err) max_err = err;
    }

    printf("max |P*A - L*U| = %g\n", max_err);

    free(result.L);
    free(result.U);
    free(result.P);

    if (max_err > 1e-10) return -1;

    return 0;
}


int main() {
    int PLU_test;
    PLU_test = test_LUFactorization();
    if (PLU_test != 0) {
        printf("LUFactorization test failed\n");
        return -1;
    }
    printf("LUFactorization test passed\n");


    PLU_test = test_PLUFactorization();
    if (PLU_test != 0) {
        printf("PLUFactorization test failed\n");
        return -1;
    }
    printf("PLUFactorization test passed\n");
    return 0;
}
