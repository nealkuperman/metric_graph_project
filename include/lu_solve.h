#ifndef LU_SOLVE_H
#define LU_SOLVE_H

#include "lu_factorization.h"
int LUSolve(const LUResult *result, const double *b, double *x);

#endif