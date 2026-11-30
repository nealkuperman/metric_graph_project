#ifndef REACTION_DIFFUSION_FD_H
#define REACTION_DIFFUSION_FD_H

#include "../include/metric_graph.h"

/*
 * Assemble u_t = d_e u_xx + alpha_e u on the graph using centered interior
 * differences and second-order Kirchhoff vertex elimination.
 *
 * The caller supplies a row-major n-by-n matrix A. Edges must first be
 * initialized with min_intervals >= 3. Return 0 on success, -1 on invalid
 * input. The matrix contents are unspecified if assembly fails.
 */
int reaction_diffusion_assemble_A(double *A, int n,
                                  const Edge *edges, int num_edges);

#endif
