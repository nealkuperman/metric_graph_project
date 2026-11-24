/**
 * Reference: https://johnfoster.pge.utexas.edu/numerical-methods-book/LinearAlgebra_LU.html
 */

#include <math.h>
#include <string.h>
#include <stdlib.h>
#include <stdio.h>
#include "lu_factorization.h"


void flatten_matrix(int n, double (*matrix)[n], double *flattened) {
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

    // equivalent to above, calloc sets memory to 0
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
    // Setting L and P to 0 is useful to ensure that the matrices are initialized correctly.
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
            fprintf(stderr, "Error: Pivot element is zero or close to zero\n");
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
            // Force the eliminated element to exactly zero for numerical stability
            result->U[j*n + i] = 0.0;
        }
    }
    return 0;
}

int PLUFactorization(double *A, int n, LUResult *result) {
    /**
    * @brief Computes the PLU decomposition of a square matrix via Doolittle's algorithm with partial pivoting such that P @ A = L @ U.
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
    // Setting L and P to 0 is useful to ensure that the matrices are initialized correctly.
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

    for (i=0; i<n; i++) {
        // 1. Determine if a pivot row swap is needed
        // 2. If a pivor row swap is needed, swap rows in U, P, and previously calculated columns of L.
        // 3. Do Gaussian elimination for row i+1 to n.
        

        // Partial Pivoting: Find the row index with the largest absolute value in the current column
        // If the pivot row is not the current row, swap the rows in U, P, and previously calculated columns of L.
        int pivot_row = i;
        for (int j=i+1; j<n; j++) {
            if (fabs(result->U[j*n + i]) > fabs(result->U[pivot_row*n + i])) {
                pivot_row = j;
            }
        }

        if (pivot_row != i) {
            // 1. Swap rows in U
            // 2. Swap rows in L for columns up to i-1. Do not want to change diagonal elements of L.
            // 3. Swap rows in P (record the swap)


            // Record the row swap in the permutation vector P
            int P_temp = result->P[i];
            result->P[i] = result->P[pivot_row];
            result->P[pivot_row] = P_temp;

            // Swap rows in U starting at column i.
            // Columns to the left of i are already zero in these rows due to allprevious elimination steps, 
            // so they do not need to be swapped (they are already equal).
            for (int col=i; col<n; col++) {
                double U_temp = result->U[i*n + col];
        
                result->U[i*n + col] = result->U[pivot_row*n + col];
                result->U[pivot_row*n + col] = U_temp;
            }
        
            // Swap previously calculated multipliers in L
            for (int col=0; col<i; col++) {
                double L_temp = result->L[i*n + col];
    
                result->L[i*n + col] = result->L[pivot_row*n + col];
                result->L[pivot_row*n + col] = L_temp;
            }
        }

        // Check that pivot (diagonal) element is not zero or close to zero. Swapping rows should eliminate this 
        // being an issue.
        if (fabs(result->U[i*n + i]) < 1e-10) {
            fprintf(stderr, "Error: Pivot element is zero or close to zero\n");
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
            // Force the eliminated element to exactly zero for numerical stability
            result->U[j*n + i] = 0.0;
        }
                
    }
    return 0;
}


