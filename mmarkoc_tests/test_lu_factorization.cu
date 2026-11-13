#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <cuda.h>
#include <unistd.h>

#define BLOCK_SIZE 3
#define TILE_WIDTH 3

typedef struct LUResult{
    double *L; // lower triangular matrix
    double *U; // upper triangular matrix
    int *P; // permutation matrix
    int n; // matrix dimension (n x n)
} LUResult;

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

// Set up diagnoal cells of the L matrix to 1.0 and set the permutation matrix P
__global__
void LPinit_kernel(double *L, int *P,int n){
	int x = blockIdx.x * blockDim.x + threadIdx.x;
	
	if(x < n){
		L[x*n+x] = 1.0;
		P[x] = x;
	}
}

// Calculate the factor 
__global__
void UFactor_kernel(double *L, double *U, int n, int i){
	int x = blockIdx.x * blockDim.x + threadIdx.x;
	int j = (i+1) + x;
   
	if(j < n){
		double factor = U[j*n+i] / U[i*n+i];
		L[j*n+i] = factor;
	}
}

// Update U by eliminating the element below the pivot
__global__
void Umatrixupdate_kernel(double *L, double *U, int n, int i){
	// k is the column and j is the row
	int x = blockIdx.x * blockDim.x + threadIdx.x;
	int y = blockIdx.y * blockDim.y + threadIdx.y;
	int k = i + x;
    int j = (i+1) + y;

	if(k < n && j < n){
		double factor = L[j*n+i];
		U[j*n+k] -= factor * U[i*n+k];
	}
}

// Host function that uses and coordinates the CUDA kernels
int LUfactorization(double *A, int n, LUResult *result){
	 
    if (result == NULL || result->L == NULL || result->U == NULL || result->P == NULL) {
        fprintf(stderr, "Error: result is NULL or one of the matrices is NULL\n");
        return -1;
    }
	
	// Memory allocation
	double *L_d, *U_d;
	int *P_d;
	size_t matrix_size = n * n * sizeof(double);		

	cudaMalloc((void **)&L_d, matrix_size);
	cudaMalloc((void **)&U_d, matrix_size);
	cudaMalloc((void **)&P_d, sizeof(int) * n);

	cudaMemcpy(U_d, A, matrix_size, cudaMemcpyHostToDevice);
	cudaMemset(L_d, 0, matrix_size);
	cudaMemset(P_d, 0, sizeof(int)*n);

	// Initialize the L and P
	LPinit_kernel<<<(n+BLOCK_SIZE-1)/BLOCK_SIZE,BLOCK_SIZE>>>(L_d,P_d,n);

	// Pivot loop
	for(int i=0;i < n; ++i){
		
		// We need to copy the pivot back to the host in order to test if
		// it is 0.
		// This is not ideal since this copy will happen with each iteration
		double pivot;
		cudaMemcpy(&pivot, &U_d[i*n+i],sizeof(double),cudaMemcpyDeviceToHost);
        if (fabs(pivot) < 1e-10) {
            fprintf(stderr, "Error: Pivot element is zero or close to zero");
            fprintf(stderr, "Error: Pivot element is %f in row %d\n", pivot, i);
			cudaFree(L_d);
			cudaFree(U_d);
			cudaFree(P_d);
            return -1;
        }

		// Keep track of how many rows and colums are left to calculate
		int rowsLeft = n - (i+1);
		int colsLeft = n - i;
		
		if(rowsLeft > 0){
			// Compute factors
			// We only need as many threads as rows left
			int thread_size =(rowsLeft + BLOCK_SIZE - 1) / BLOCK_SIZE;
	    	UFactor_kernel<<<thread_size,BLOCK_SIZE>>>(L_d,U_d,n,i);
	
			// 2D kernel to eliminate the submatrix
			dim3 dimGrid((colsLeft + BLOCK_SIZE - 1) / BLOCK_SIZE,(rowsLeft + BLOCK_SIZE - 1) / BLOCK_SIZE);
			dim3 dimBlock(BLOCK_SIZE,BLOCK_SIZE);
			Umatrixupdate_kernel<<<dimGrid,dimBlock>>>(L_d,U_d,n,i);
		}	
	}

	// Copy back to the host memory
	cudaMemcpy(result->L,L_d,matrix_size,cudaMemcpyDeviceToHost);
	cudaMemcpy(result->U,U_d,matrix_size,cudaMemcpyDeviceToHost);
	cudaMemcpy(result->P,P_d,sizeof(int)*n,cudaMemcpyDeviceToHost);

	cudaFree(L_d);
	cudaFree(U_d);
	cudaFree(P_d);
	
	return 0;
}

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

__global__
void matmul_kernel(double *M, double *N, double *P, int n){
	__shared__ double Mds[TILE_WIDTH][TILE_WIDTH];
	__shared__ double Nds[TILE_WIDTH][TILE_WIDTH];

	int bx = blockIdx.x; int by = blockIdx.y;
	int tx = threadIdx.x; int ty = threadIdx.y;

	int Row = by * TILE_WIDTH + ty;
	int Col = bx * TILE_WIDTH + tx;

	double Pvalue = 0;
	for (int ph = 0; ph < n/TILE_WIDTH; ++ph){
		
		if ((Row < n) && (ph*TILE_WIDTH+tx) < n)
			Mds[ty][tx] = M[Row*n + ph*TILE_WIDTH + tx];
		else Mds[ty][tx] = 0.0f;
		if ((ph*TILE_WIDTH+ty) < n && Col < n)
			Nds[ty][tx] = N[(ph*TILE_WIDTH + ty)*n + Col];
		else Nds[ty][tx] = 0.0f;
		__syncthreads();

		for (int k = 0; k < TILE_WIDTH; ++k){
			Pvalue += Mds[ty][k] * Nds[k][tx];
		}
		__syncthreads();
	}

	if (Row < n && Col < n)
		P[Row*n + Col] = Pvalue;
}


int main(int argc, const char *argv[]){

    double A[9] = {2, 5, 8, 5, 2, 2, 7, 5, 6};
    double LU[9] = {0};   // important: start at 0

    int n = 3;
    LUResult result = {0};
    initLUResult(&result, n);
    LUfactorization(A, n, &result);

	size_t matrix_size = sizeof(double) * n * n;
	double *L_d, *U_d, *LU_d;
	cudaMalloc((void **) &L_d,matrix_size);
	cudaMalloc((void **) &U_d,matrix_size);
	cudaMalloc((void **) &LU_d,matrix_size);

	cudaMemcpy(L_d,result.L,matrix_size,cudaMemcpyHostToDevice);
	cudaMemcpy(U_d,result.U,matrix_size,cudaMemcpyHostToDevice);

	dim3 dimGrid((n+BLOCK_SIZE-1)/BLOCK_SIZE, (n+BLOCK_SIZE-1/BLOCK_SIZE));
	dim3 dimBlock(BLOCK_SIZE,BLOCK_SIZE);
    matmul_kernel<<<dimGrid,dimBlock>>>(L_d, U_d, LU_d, n);
	//matmul(result.L,result.U,LU,n);

	cudaMemcpy(LU,LU_d,matrix_size,cudaMemcpyDeviceToHost);
	
    double max_err = 0.0;
    for (int i = 0; i < n * n; i++) {
        double err = fabs(A[i] - LU[i]);
        if (err > max_err) max_err = err;
    }
    printf("max |A - L*U| = %g\n", max_err);
    if (max_err > 1e-10) return 1;  // fail

	cudaFree(L_d);
	cudaFree(U_d);
	cudaFree(LU_d);
    free(result.L);
    free(result.U);
    free(result.P);

    return 0;
}

// There is an inherent dependency in this Algorithm K needs value of K-1 to be calculated
// so it can't be parallelized
/* 
__global__
void LUFactorization_kernel(double *A, int n, LUResult *result){	
	
	int x = blockIdx.x * blockDim.x + threadIdx.x;
	int y = blockIdx.y * blockDim.y + threadIdx.y;

	if(x < n){
		// Put 1.0 in diagonal cells
		result->[x*n+x] = 1.0;
		result->P[x] = x;
	}
    
	if(x < n)}        
		// Check that pivot (diagonal) element is not zero or  close to zero
        if (fabs(result->U[x*n + x]) < 1e-10) {
            fprintf(stderr, "Error: Pivot element is zero or close to zero");
            fprintf(stderr, "Error: Pivot element is %f in row %d\n", result->U[x*n + x], x);
            return -1;
        }
	}

    // j is row index of the element to be eliminated
    int j = x + 1;
	if(j < n){
        // Loop through rows, starting from the next row (i+1)
		double factor = result->U[j*n+x] / result->U[x*n+x]
        // update L with the multiplier factor
        result->L[j*n + x] = factor;
		
        // update U by eliminating the element below the pivot
		if(x < n){
            // Loop through columns, starting from the pivot column (i)
            result->U[j*n + x] -= factor * result->U[i*n + k];
		}

	} 

}
*/
