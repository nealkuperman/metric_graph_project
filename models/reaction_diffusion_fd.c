#include "reaction_diffusion_fd.h"

#include <math.h>
#include <stdint.h>
#include <stddef.h>
#include <string.h>

static int validate_edges(const Edge *edges, int num_edges, int n) {
    if (edges == NULL || num_edges <= 0 || n <= 0) {
        return -1;
    }

    int offset = 0;
    for (int e = 0; e < num_edges; e++) {
        const Edge *edge = &edges[e];
        if (edge->N < 3 || edge->offset != offset ||
            edge->N - 1 > n - offset ||
            !isfinite(edge->h) || edge->h <= 0.0 ||
            !isfinite(edge->d) || edge->d <= 0.0 ||
            !isfinite(edge->alpha)) {
            return -1;
        }
        double beta_e = edge->d / (edge->h * edge->h);
        if (!isfinite(beta_e)) {
            return -1;
        }
        offset += edge->N - 1;
    }
    return offset == n ? 0 : -1;
}


static void assemble_interior(double *A, int n, const Edge *edges, int num_edges) {
    for (int e = 0; e < num_edges; e++) {
        const Edge *edge = &edges[e];
        double beta_e = edge->d / (edge->h * edge->h);

        for (int j = 1; j < edge->N; j++) {
            int row = metric_graph_node_index(edge, j);
            size_t base = (size_t)row * (size_t)n;
            
            // Diagonal
            A[base + row] += -2.0 * beta_e + edge->alpha;

            // Left interior neighbor
            if (j > 1) {
                A[base + row - 1] += beta_e;
            }

            // Right interior neighbor
            if (j < edge->N - 1) {
                A[base + row + 1] += beta_e;
            }
        }
    }
}

static int assemble_vertices(double *A, int n, const Edge *edges, int num_edges) {
    for (int e = 0; e < num_edges; e++) {
        const Edge *edge = &edges[e];
        double beta = edge->d / (edge->h * edge->h);

        for (int endpoint = 0; endpoint < 2; endpoint++) {
            int vertex = endpoint == 0 ? edge->start_node : edge->end_node;
            int near_j = endpoint == 0 ? 1 : edge->N - 1;
            int row = metric_graph_node_index(edge, near_j);

            double weight_sum = 0.0;
            for (int k = 0; k < num_edges; k++) {
                if (edges[k].start_node == vertex ||
                    edges[k].end_node == vertex) {
                    weight_sum += edges[k].d / edges[k].h;
                }
            }
            if (!isfinite(weight_sum) || weight_sum <= 0.0) {
                return -1;
            }

            for (int k = 0; k < num_edges; k++) {
                const Edge *other = &edges[k];
                int other_near, other_next;
                if (other->start_node == vertex) {
                    other_near = 1;
                    other_next = 2;
                } else if (other->end_node == vertex) {
                    other_near = other->N - 1;
                    other_next = other->N - 2;
                } else {
                    continue;
                }

                double c = (other->d / other->h) / (3.0 * weight_sum);
                int near = metric_graph_node_index(other, other_near);
                int next = metric_graph_node_index(other, other_next);
                size_t base = (size_t)row * (size_t)n;
                A[base + near] += 4.0 * beta * c;
                A[base + next] -= beta * c;
            }
        }
    }
    return 0;
}

void reset_matrix(double *A, int n) {
    size_t A_mem_size = (size_t)n * (size_t)n * sizeof(*A);
    memset(A, 0, A_mem_size); //set to zero before assembling
}


int reaction_diffusion_assemble_A(double *A, int n, const Edge *edges, int num_edges) {
    if (validate_edges(edges, num_edges, n) != 0) {
        return -1;
    }
    
    if (A == NULL || n <= 0 || (size_t)n > SIZE_MAX / (size_t)n / sizeof(*A)) {
        return -1;
    }

    // size_t A_mem_size = (size_t)n * (size_t)n * sizeof(*A);
    // memset(A, 0, A_mem_size); //set to zero before assembling
    reset_matrix(A, n);
    assemble_interior(A, n, edges, num_edges);
    return assemble_vertices(A, n, edges, num_edges);
}
