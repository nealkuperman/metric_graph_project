#ifndef RK4_GPU_H
#define RK4_GPU_H

#include <cuda_runtime.h>

/*
 * One RK4 step for U' = A U + G(t).
 *
 * A_d is an n-by-n row-major matrix on the GPU.
 * Every other non-NULL pointer also refers to an n-element GPU array.
 *
 * Pass NULL for g_start_d, g_mid_d, and g_end_d when there is no forcing.
 * u_old_d and u_new_d must be different arrays. The four k arrays and
 * u_stage_d must be separate work arrays.
 *
 * This function launches kernels but does not allocate, copy, or
 * synchronize. The caller checks execution with cudaDeviceSynchronize()
 * before reading the result on the CPU.
 */
cudaError_t gpu_rk4_step(const double *A_d, int n, double dt,
                         const double *u_old_d, double *u_new_d,
                         const double *g_start_d,
                         const double *g_mid_d,
                         const double *g_end_d,
                         double *k1_d, double *k2_d,
                         double *k3_d, double *k4_d,
                         double *u_stage_d);



#endif