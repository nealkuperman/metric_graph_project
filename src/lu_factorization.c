/**
 * Reference: https://johnfoster.pge.utexas.edu/numerical-methods-book/LinearAlgebra_LU.html
 */

#include <math.h>
#include <string.h>
#include <stdlib.h>
#include <stdio.h>

typedef struct LUResult{
    double *L; // lower triangular matrix
    double *U; // upper triangular matrix
    int *P; // permutation matrix
    int n; // matrix dimension (n x n)
} LUResult;


void flatten_matrix(double *matrix, int n, double *flattened) {
    int i, j;
    for (i = 0; i < n; i++) {
        for (j = 0; j < n; j++) {
            flattened[i * n + j] = matrix[i][j];
        }
    }
}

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

int LUFactorization(double *A, int n, LUResult *result) {
    /**
    * @brief Computes the LU decomposition of a square matrix via Doolittle's algorithm (no pivoting) such that A = L @ U.
    * 
    * Detailed description goes here. This function takes the width and height
    * and multiplies them together, checking for negative bounds.
    * 
    * @param A The input matrix.
    * @param n The dimension of the matrix.
    * @param result The struct containing the L, U, and P matrices.
    * @return 0 if successful, -1 if an error occurs
    */

    if (result == NULL || result->L == NULL || result->U == NULL || result->P == NULL) {
        fprintf(stderr, "Error: result is NULL or one of the matrices is NULL\n");
        return -1;
    }

    // copy A to U and initialize L to identity and P to identity permutation.
    memcpy(result->U, A, sizeof(double) * n * n);
    memset(result->L, 0, sizeof(double) * n * n);
    memset(result->P, 0, sizeof(int) * n);
    
    int i;

    // set L to identity matrix and P to identity permutation. Storing P as a 
    // vector of indices, where P[i] = i means that the i-th row/column is not swapped.
    for (i=0; i<n; i++) {
        result->L[i*n+i] = 1.0;
        result->P[i] = i;
    }

    // i is row/column index of the pivot element
    for (i=0; i<n; i++) {

        // Check that pivot (diagonal) element is not zero or  close to zero
        if (fabs(result->U[i*n + i]) < 1e-10) {
            fprintf(stderr, "Error: Pivot element is zero or close to zero");
            fprintf(stderr, "Error: Pivot element is %f in row %d\n", result->U[i*n + i], i);
            return -1;
        }

        // j is row index of the element to be eliminated
        for (int j=i+1; j<n; j++) {
            // Loop through rows, starting from the next row (i+1)
            
            double factor = result->U[j*n + i] / result->U[i*n + i];

            // update L with the multiplier factor
            result->L[j*n + i] = factor;

            // update U by eliminating the element below the pivot
            for (int k=i; k<n; k++) {
                // Loop through columns, starting from the pivot column (i)
                result->U[j*n + k] -= factor * result->U[i*n + k];

            }
        }
    }
    return 0;
}



int main() {
    return 0;
}