#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "../include/lu_factorization.h"
#include "../include/lu_solve.h"


void freeLUResult(LUResult *result) {
    if (result == NULL) {
        return;
    }

    free(result->L);
    free(result->U);
    free(result->P);

    result->L = NULL;
    result->U = NULL;
    result->P = NULL;
    result->n = 0;
}

int main(void) {
    int n = 3;

    double A[9] = {
        2, 5, 8,
        5, 2, 2,
        7, 5, 6
    };

    double b[3] = {36, 15, 35};
    
    LUResult result_LU = {0};
    LUResult result_PLU = {0};

    double x_LU[3] = {0};
    double x_PLU[3] = {0};
    double x_exact[3] = {1, 2, 3};

    if (initLUResult(&result_LU, n) != 0 ||
        initLUResult(&result_PLU, n) != 0) {
        freeLUResult(&result_LU);
        freeLUResult(&result_PLU);
        return 1;
    }

    // LU without pivoting
    if (LUFactorization(A, n, &result_LU) == 0 &&
        LUSolve(&result_LU, b, x_LU) == 0) {

        printf("LU solution:\n");
        int correct = 1;
        for (int i = 0; i < n; i++) {
            printf("x[%d] = %.2f\n", i, x_LU[i]);
            if (fabs(x_LU[i] - x_exact[i]) > 1e-10) {
                correct = 0;
            }
        }   
        if (correct) {
            printf("LU solution is correct\n");
        } else {
            printf("LU solution is incorrect\n");
        }
    } else {
        printf("LU failed\n");
    }

    // PLU with partial pivoting
    if (PLUFactorization(A, n, &result_PLU) == 0 &&
        LUSolve(&result_PLU, b, x_PLU) == 0) {

        printf("\nPLU solution:\n");
        int correct = 1;
        for (int i = 0; i < n; i++) {
            printf("x[%d] = %.2f\n", i, x_PLU[i]);
            if (fabs(x_PLU[i] - x_exact[i]) > 1e-10) {
                correct = 0;
            }
        }
        if (correct) {
            printf("PLU solution is correct\n");
        } else {
            printf("PLU solution is incorrect\n");
        }
    } else {
        printf("PLU failed\n");
    }

    freeLUResult(&result_LU);
    freeLUResult(&result_PLU);

    return 0;
}