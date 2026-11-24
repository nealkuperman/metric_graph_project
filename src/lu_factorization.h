#ifndef LU_FACTORIZATION_H
#define LU_FACTORIZATION_H

typedef struct LUResult{
    double *L; // lower triangular matrix
    double *U; // upper triangular matrix
    int *P; // permutation matrix
    int n; // matrix dimension (n x n)
} LUResult;

int initLUResult(LUResult *result, int n);
int LUFactorization(double *A, int n, LUResult *result);
int PLUFactorization(double *A, int n, LUResult *result);
void flatten_matrix(int n, double (*matrix)[n], double *flattened);

#endif