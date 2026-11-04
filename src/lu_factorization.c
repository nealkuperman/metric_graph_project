/**
 * Starting from https://johnfoster.pge.utexas.edu/numerical-methods-book/LinearAlgebra_LU.html
 */

#include <cmath>
#include <string.h>
#include <stdlib.h>
#include <stdio.h>

struct LUResult {
    double *L; // lower triangular matrix
    double *U; // upper triangular matrix
    int *P; // permutation matrix
    int n; // matrix dimension (n x n)
};


int initLUResult(LUResult *result, int n) {
    // result->L = (double *)malloc(sizeof(double) * n * n);
    // result->U = (double *)malloc(sizeof(double) * n * n);
    // result->P = (int *)malloc(sizeof(int) * n);
    // result->n = n;
    // memset(result->L, 0, sizeof(double) * n * n);
    // memset(result->U, 0, sizeof(double) * n * n);
    // memset(result->P, 0, sizeof(int) * n);
    
    if (result == NULL) {
        fprintf(stderr, "Error: Invalid LUResult\n");
        return -1;
    }
    if (n <= 0) {
        fprintf(stderr, "Error: Invalid size\n");
        return -1;
    }

    // equivalent to above
    result->L = (double *)calloc(n * n, sizeof(double));
    result->U = (double *)calloc(n * n, sizeof(double));
    result->P = (int *)calloc(n, sizeof(int));
    result->n = n;

    // check that calloc succeeded
    if (result->L == NULL || result->U == NULL || result->P == NULL) {
        free(result->L);  // free() on NULL is safe
        free(result->U);
        free(result->P);
        result->L = NULL;
        result->U = NULL;
        result->P = NULL;
        result->n = 0;
        fprintf(stderr, "Error: Failed to initialize LUResult\n");
        return -1;
    }
    return 0;
}

void LUFactorization(double *A, int n, LUResult *result) {
// """
//     Computes the LU decomposition of a square matrix via Doolittle's algorithm (no pivoting) such that A = L @ U.

//     Parameters:
//         matrix (ndarray): A square matrix of shape (n, n)

//     Returns:
//         L (ndarray): Lower triangular matrix with 1s on the diagonal
//         U (ndarray): Upper triangular matrix

//     Notes:
//         Does not use partial pivoting. Prefer plu_decomposition for numerical stability when pivots may be small or zero.
//     """
//     n = matrix.shape[0]
//     L = np.eye(n, dtype=float)
//     U = matrix.copy().astype(float)
    
//     for i in range(n):
//         for j in range(i + 1, n):
//             # Calculate the multiplier factor
//             factor = U[j, i] / U[i, i]
//             L[j, i] = factor
//             # Eliminate the entry below the pivot
//             U[j, i:] -= factor * U[i, i:]
            
//     return L, U

    /**
    * @brief Computes the LU decomposition of a square matrix via Doolittle's algorithm (no pivoting) such that A = L @ U.
    * 
    * Detailed description goes here. This function takes the width and height
    * and multiplies them together, checking for negative bounds.
    * 
    * @param A The input matrix.
    * @param n The dimension of the matrix.
    * @param result The struct containing the L, U, and P matrices.
    * @return void
    */
    if (result == NULL || result->L == NULL || result->U == NULL || result->P == NULL) {
        fprintf(stderr, "Error: result is NULL or one of the matrices is NULL\n");
        return;
    }

    memcpy(result->U, A, sizeof(double) * n * n);
    memset(result->L, 0, sizeof(double) * n * n);
    memset(result->P, 0, sizeof(int) * n);
    
    // set L to identity matrix
    int i;
    for (i=0; i<n; i++) {
        result->L[i*n+i] = 1.0;
        result->P[i*n+i] = 1.0;
    }


    int i;  // i is row/column index of the pivot element
    for (i=0; i<n; i++) {

        int j;  // j is row index of the element to be eliminated
        for (j=i+1; j<n; j++) {
            // Loop through rows, starting from the next row (i+1)
            int index = j*n+i;
            
            double factor = A[j*n+i] / A[i*n+i];
            A[j*n+i] = factor;
            for (k=i; k<n; k++) {
                // Loop through columns, starting from the pivot column (i)
                A[j*n+k] -= factor * A[i*n+k];
            }
        }
    }
}



int main() {
    return 0;
}