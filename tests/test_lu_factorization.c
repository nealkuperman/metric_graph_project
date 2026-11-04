#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "../src/lu_factorization.h"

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

int main() {

    // A = np.array([[2, 5, 8], 
    //     [5, 2, 2], 
    //     [7, 5, 6]], dtype=float)

    // L_lu, U_lu = lu_decomposition(A)
    // print("--- Custom LU Implementation ---")
    // print("L:\n", L_lu, "\n")
    // print("U:\n", U_lu, "\n")
    // print("Verification (A ≈ L @ U):", np.allclose(A, L_lu @ U_lu))
    // print("\n")

    double A[9] = {2, 5, 8, 5, 2, 2, 7, 5, 6};
    double LU[9] = {0};   // important: start at 0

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
    if (max_err > 1e-10) return 1;  // fail
    


    free(result.L);
    free(result.U);
    free(result.P);
    return 0;
}
