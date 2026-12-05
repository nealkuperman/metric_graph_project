#include "rk4_gpu.h"
#include <stddef.h>
#include <nvtx3/nvToolsExt.h>

/* Helper macro to push a colored NVTX range cleanly in C or C++ */
#define NVTX_PUSH_COLOR(name, color_argb)                          \
    do {                                                           \
        nvtxEventAttributes_t attr = {0};                          \
        attr.version = NVTX_VERSION;                               \
        attr.size = NVTX_EVENT_ATTRIB_STRUCT_SIZE;                 \
        attr.colorType = NVTX_COLOR_ARGB;                          \
        attr.color = (color_argb);                                 \
        attr.messageType = NVTX_MESSAGE_TYPE_ASCII;                \
        attr.message.ascii = (name);                               \
        nvtxRangePushEx(&attr);                                    \
    } while (0)

#define NVTX_POP() nvtxRangePop()

/* One thread computes one entry of A*u + g. */
__global__ static void apply_A_with_forcing_kernel(const double *A, const double *u, const double *g, double *result, int n) {
    /*
    Compute matrix-vector product A*u. If g is not NULL, add g to the result.
    Each thread computes one entry of the result vector.
    
    A is the coefficient matrix of the discretized PDE
    u is the solution vector
    result is the vector where the matrix-vector product will be stored
    n is the number of rows/columns in the matrix, and also the length of the U and the solution vector
    g is the forcing vector
    */
    

    int row = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (row >= n) { 
        //return right away if row is out of bounds
        return;
    }

    double sum = 0.0;
    //size_t row_start = (size_t)row * (size_t)n;

    //for (int col = 0; col < n; col++) {
    //    sum += A[row_start + (size_t)col] * u[col];
    //}

	for (int col = 0; col < n; col++) {
    	sum += A[(size_t)col * (size_t)n + (size_t)row] * u[col];
	}
	
    result[row] = sum + (g == NULL ? 0.0 : g[row]);
}

/* Form the vector at which the next slope will be evaluated. */
__global__ static void make_stage_kernel(const double *u_old, const double *k,
                                         double scale, double *u_stage, int n) {

    /*
    Compute u_stage = u_old + scale * k, using slope K_i to form S_{i+1}
    Note: U_stage = S in the RK4 method
    

    u_old is the solution vector at the previous time step
    k is the k-th stage of the RK4 method
    u_stage is the stage vector
    n is the number of rows/columns in the matrix, and also the length of the U and the solution vector
    */

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n){
        return;
    }
    u_stage[i] = u_old[i] + scale * k[i];
}

/* Combine the four slopes into U at the next time step. */
__global__ static void finish_step_kernel(const double *u_old,
                                          const double *k1, const double *k2,
                                          const double *k3, const double *k4,
                                          double dt, double *u_new, int n) {


    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n){
        return;
    }

    double stage_sum = k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i];
    u_new[i] = u_old[i] + dt * stage_sum / 6.0;
}

cudaError_t gpu_rk4_step(const double *A_d, int n, double dt,
                         const double *u_old_d, double *u_new_d,
                         const double *g_start_d, const double *g_mid_d, const double *g_end_d, 
                         double *k1_d, double *k2_d, double *k3_d, double *k4_d, double *u_stage_d) {
   
    if (n < 1 || !(dt > 0.0) || A_d == NULL || 
        u_old_d == NULL || u_new_d == NULL || u_stage_d == NULL ||
        k1_d == NULL || k2_d == NULL || k3_d == NULL || k4_d == NULL) {
        return cudaErrorInvalidValue;
    }

	/* Outer Level 0 Range: Encloses all 8 kernel launches in one time step */
    NVTX_PUSH_COLOR("RK4_Step", 0xFF34495E); // Slate gray

    const int threads_per_block = 128;
    const int blocks = (n - 1) / threads_per_block + 1;

	// --- Stage 1: K1 & S2 ---
    NVTX_PUSH_COLOR("Stage1_K1_S2", 0xFF2ECC71); // Green
    // Compute K1 = A*U_old + G(t).
    apply_A_with_forcing_kernel<<<blocks, threads_per_block>>>(
        A_d, u_old_d, g_start_d, k1_d, n);

    // Compute S2 = U_old + (dt/2)*K1.
    make_stage_kernel<<<blocks, threads_per_block>>>(
        u_old_d, k1_d, 0.5 * dt, u_stage_d, n);
	NVTX_POP();

	// --- Stage 2: K2 & S3 ---
    NVTX_PUSH_COLOR("Stage2_K2_S3", 0xFF3498DB); // Blue
    // Compute K2 = A*S2 + G(t + dt/2).
    apply_A_with_forcing_kernel<<<blocks, threads_per_block>>>(
        A_d, u_stage_d, g_mid_d, k2_d, n);

    // Compute S3 = U_old + (dt/2)*K2.
    make_stage_kernel<<<blocks, threads_per_block>>>(
        u_old_d, k2_d, 0.5 * dt, u_stage_d, n);
	NVTX_POP();

	// --- Stage 3: K3 & S4 ---
    NVTX_PUSH_COLOR("Stage3_K3_S4", 0xFF9B59B6); // Purple
    // Compute K3 = A*S3 + G(t + dt/2).
    apply_A_with_forcing_kernel<<<blocks, threads_per_block>>>(
        A_d, u_stage_d, g_mid_d, k3_d, n);

    // Compute S4 = U_old + dt*K3.
    make_stage_kernel<<<blocks, threads_per_block>>>(
        u_old_d, k3_d, dt, u_stage_d, n);
	NVTX_POP();

	// --- Stage 4: K4 ---
    NVTX_PUSH_COLOR("Stage4_K4", 0xFFE67E22); // Orange
    // Compute K4 = A*S4 + G(t + dt).
    apply_A_with_forcing_kernel<<<blocks, threads_per_block>>>(
        A_d, u_stage_d, g_end_d, k4_d, n);
	NVTX_POP();

	// --- Combine Slopes ---
    NVTX_PUSH_COLOR("Finish_Update", 0xFFE74C3C); // Red
    finish_step_kernel<<<blocks, threads_per_block>>>(
        u_old_d, k1_d, k2_d, k3_d, k4_d, dt, u_new_d, n);
	NVTX_POP();

    // Return the GPU/CUDA error status after launching the kernels
    // Does not tell us if the kernels executed successfully.
	NVTX_POP(); // End RK4_Step
    return cudaGetLastError();
}
