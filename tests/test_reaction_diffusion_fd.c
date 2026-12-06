#include <math.h>
#include <stdio.h>

#include "../include/metric_graph.h"
#include "../models/reaction_diffusion_fd.h"

#define NUM_EDGES 3
#define NUM_NODES 6

/* Three identical edges, each with two interior unknowns. */
static const double diffusion_matrix_6x6[NUM_NODES][NUM_NODES] = {
    {-14,   8,   4,  -1,   4,  -1},
    {  8, -14,  -1,   4,  -1,   4},
    {  4,  -1, -14,   8,   4,  -1},
    { -1,   4,   8, -14,  -1,   4},
    {  4,  -1,   4,  -1, -14,   8},
    { -1,   4,  -1,   4,   8, -14}
};

/* N=3, d=(1,1,2), alpha=0: the vertex weights are 1:1:2. */
static const double heterogeneous_matrix_6x6[NUM_NODES][NUM_NODES] = {
    {-15,     33.0/4.0,    3,      -3.0/4.0,     6,    -3.0/2.0 },
    {33.0/4.0,   -15,   -3.0/4.0,      3,     -3.0/2.0,    6    },
    {  3,      -3.0/4.0,  -15,      33.0/4.0,    6,    -3.0/2.0 },
    {-3.0/4.0,     3,    33.0/4.0,    -15,    -3.0/2.0,    6    },
    {  6,      -3.0/2.0,    6,      -3.0/2.0,   -24,       15   },
    {-3.0/2.0,     6,   -3.0/2.0,       6,        15,     -24   }
};

static const double reaction_diffusion_matrix_9x9[9][9] = {
    {-206.0/9.0,  128.0/9.0,     0,      64.0/9.0,   -16.0/9.0,   0,        64.0/9.0,   -16.0/9.0,    0      },
    {     16,        -30,        16,         0,          0,       0,          0,            0,        0      },
    {     0,      128.0/9.0,  -206.0/9.0,    0,      -16.0/9.0, 64.0/9.0,     0,       -16.0/9.0,  64.0/9.0  },
    {64.0/9.0,    -16.0/9.0,      0,    -206.0/9.0,   128.0/9.0,  0,        64.0/9.0,  -16.0/9.0,     0      },
    {     0,          0,          0,         16,        -30,      16,         0,            0,        0      },
    {     0,      -16.0/9.0,   64.0/9.0,      0,      128.0/9.0, -206.0/9.0,  0,       -16.0/9.0,  64.0/9.0  },
    {64.0/9.0,    -16.0/9.0,      0,      64.0/9.0,  -16.0/9.0,    0,      -206.0/9.0,  128.0/9.0,    0      },
    {     0,          0,          0,          0,         0,        0,         16,         -30,        16     },
    {     0,      -16.0/9.0,   64.0/9.0,      0,     -16.0/9.0,  64.0/9.0,     0,       128.0/9.0, -206.0/9.0}
};

static const double mixed_grid_matrix_10x10[10][10] = {
    { -12,    8,    4,   -1,   0,   4,   -1,   0,    0,   0},
    {   8,  -12,    0,   -1,   4,   0,    0,   0,   -1,   4},
    {   4,   -1,  -12,    8,   0,   4,   -1,   0,    0,   0},
    {   0,    0,    9,  -16,   9,   0,    0,   0,    0,   0},
    {  -1,    4,    0,    8, -12,   0,    0,   0,   -1,   4},
    {   4,   -1,    4,   -1,   0, -12,    8,   0,    0,   0},
    {   0,    0,    0,    0,   0,   9,  -16,   9,    0,   0},
    {   0,    0,    0,    0,   0,   0,    9, -16,    9,   0},
    {   0,    0,    0,    0,   0,   0,    0,   9,  -16,   9},
    {  -1,    4,    0,   -1,   4,   0,    0,   0,    8, -12}
};

static int check_matrix(const double *A, double alpha) {
    const double tolerance = 1e-12;

    for (int i = 0; i < NUM_NODES; i++) {
        for (int j = 0; j < NUM_NODES; j++) {
            double expected = diffusion_matrix_6x6[i][j] + (i == j ? alpha : 0.0);
            double actual = A[i * NUM_NODES + j];
            if (fabs(actual - expected) > tolerance) {
                fprintf(stderr, "A[%d,%d]: expected %.12g, got %.12g\n",
                        i, j, expected, actual);
                return 1;
            }
        }
    }
    return 0;
}

static int check_full_matrix(const double *A, const double *expected, int n, const char *case_name) {
    for (int row = 0; row < n; row++) {
        for (int col = 0; col < n; col++) {
            double actual = A[row * n + col];
            double target = expected[row * n + col];
            if (fabs(actual - target) > 1e-12) {
                fprintf(stderr, "%s A[%d,%d]: expected %.12g, got %.12g\n", case_name, row, col, target, actual);
                return 1;
            }
        }
    }
    return 0;
}

static int test_four_intervals(void) {
    int N = 9;
    Edge edges[NUM_EDGES] = {
        {.edge_id = 0, .start_node = 0, .end_node = 1, .length = 1.0, .d = 1.0, .alpha = 2.0, .h = 0.25},
        {.edge_id = 1, .start_node = 0, .end_node = 1, .length = 1.0, .d = 1.0, .alpha = 2.0, .h = 0.25},
        {.edge_id = 2, .start_node = 0, .end_node = 1, .length = 1.0, .d = 1.0, .alpha = 2.0, .h = 0.25}
    };

    int n = metric_graph_initialize_edges(edges, NUM_EDGES, 3);
    if (n != N || edges[0].offset != 0 ||
        edges[1].offset != 3 || edges[2].offset != 6) {
        fprintf(stderr, "N=4 grid has incorrect size or offsets\n");
        return 1;
    }

    double A[N * N];
    if (reaction_diffusion_assemble_A(A, n, edges, NUM_EDGES) != 0) {
        fprintf(stderr, "N=4 matrix assembly failed\n");
        return 1;
    }

    return check_full_matrix(A, &reaction_diffusion_matrix_9x9[0][0], N, "N=4");
}

static int test_mixed_lengths(void) {
    enum { N = 10 };
    Edge edges[NUM_EDGES] = {
        {.edge_id = 0, .start_node = 0, .end_node = 1, .length = 1.0, .d = 1.0, .alpha = 2.0, .h = 1.0 / 3.0},
        {.edge_id = 1, .start_node = 0, .end_node = 1, .length = 4.0 / 3.0, .d = 1.0, .alpha = 2.0, .h = 1.0 / 3.0},
        {.edge_id = 2, .start_node = 0, .end_node = 1, .length = 2.0, .d = 1.0, .alpha = 2.0, .h = 1.0 / 3.0}
    };
    const int expected_intervals[NUM_EDGES] = {3, 4, 6};
    const int expected_offsets[NUM_EDGES] = {0, 2, 5};

    int n = metric_graph_initialize_edges(edges, NUM_EDGES, 3);
    if (n != N) {
        fprintf(stderr, "Mixed grid: expected %d unknowns, got %d\n", N, n);
        return 1;
    }
    for (int e = 0; e < NUM_EDGES; e++) {
        if (edges[e].N != expected_intervals[e] ||
            edges[e].offset != expected_offsets[e]) {
            fprintf(stderr, "Mixed grid: edge %d has incorrect N or offset\n", e);
            return 1;
        }
    }

    double A[N * N];
    if (reaction_diffusion_assemble_A(A, n, edges, NUM_EDGES) != 0) {
        fprintf(stderr, "Mixed-grid matrix assembly failed\n");
        return 1;
    }

    /* Full 10-by-10 matrix for edges with 3, 4, and 6 intervals. */
    return check_full_matrix(A, &mixed_grid_matrix_10x10[0][0], N, "Mixed grid");
}

static int test_heterogeneous_diffusion(void) {
    Edge edges[NUM_EDGES] = {
        {.edge_id = 0, .start_node = 0, .end_node = 1, .length = 1.0, .d = 1.0, .alpha = 0.0, .h = 1.0 / 3.0},
        {.edge_id = 1, .start_node = 0, .end_node = 1, .length = 1.0, .d = 1.0, .alpha = 0.0, .h = 1.0 / 3.0},
        {.edge_id = 2, .start_node = 0, .end_node = 1, .length = 1.0, .d = 2.0, .alpha = 0.0, .h = 1.0 / 3.0}
    };
    int n = metric_graph_initialize_edges(edges, NUM_EDGES, 3);
    if (n != NUM_NODES) {
        fprintf(stderr, "Heterogeneous grid: expected %d nodes, got %d\n", NUM_NODES, n);
        return 1;
    }

    double A[NUM_NODES * NUM_NODES];
    if (reaction_diffusion_assemble_A(A, n, edges, NUM_EDGES) != 0) {
        fprintf(stderr, "Heterogeneous matrix assembly failed\n");
        return 1;
    }
    return check_full_matrix(A, &heterogeneous_matrix_6x6[0][0], n,
                             "Heterogeneous diffusion");
}

int main(void) {
    Edge edges[NUM_EDGES] = {
        {.edge_id = 0, .start_node = 0, .end_node = 1, .length = 1.0, .d = 1.0, .alpha = 0.0, .h = 1.0 / 3.0},
        {.edge_id = 1, .start_node = 0, .end_node = 1, .length = 1.0, .d = 1.0, .alpha = 0.0, .h = 1.0 / 3.0},
        {.edge_id = 2, .start_node = 0, .end_node = 1, .length = 1.0, .d = 1.0, .alpha = 0.0, .h = 1.0 / 3.0}
    };

    int n = metric_graph_initialize_edges(edges, NUM_EDGES, 3);
    if (n != NUM_NODES) {
        fprintf(stderr, "Expected %d interior unknowns, got %d\n", NUM_NODES, n);
        return 1;
    }

    double A[NUM_NODES * NUM_NODES];
    for (int i = 0; i < NUM_NODES * NUM_NODES; i++) {
        A[i] = 123.0;
    }

    /* Assemble and check the diffusion-only matrix. */
    if (reaction_diffusion_assemble_A(A, n, edges, NUM_EDGES) != 0 ||
        check_matrix(A, 0.0) != 0) {
        return 1;
    }

    /* Reassemble with reaction: alpha adds 2 to each diagonal entry. */
    for (int e = 0; e < NUM_EDGES; e++) {
        edges[e].alpha = 2.0;
    }
    if (reaction_diffusion_assemble_A(A, n, edges, NUM_EDGES) != 0 ||
        check_matrix(A, 2.0) != 0) {
        return 1;
    }

    if (test_four_intervals() != 0 || test_mixed_lengths() != 0 ||
        test_heterogeneous_diffusion() != 0) {
        return 1;
    }

    puts("Diffusion and reaction-diffusion assembly tests passed");
    return 0;
}
