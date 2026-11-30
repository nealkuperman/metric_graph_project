#ifndef METRIC_GRAPH_H
#define METRIC_GRAPH_H

/*
 * Edge and grid data. The d and alpha fields remain here while the existing
 * model is being split; graph routines do not interpret those coefficients.
 */
typedef struct Edge {
    int edge_id;
    int start_node;
    int end_node;
    int offset;

    double length;
    double d;
    double alpha;
    double h;
    int N;
} Edge;

/*
 * Set N, actual h, and offset for each edge. h is the requested spacing on
 * input. min_intervals is supplied by the discretization (3 for the current
 * second-order Kirchhoff stencil). Return the total number of interior
 * unknowns, or -1 for invalid input or overflow.
 */
int metric_graph_initialize_edges(Edge *edges, int num_edges, int min_intervals);

/* Count interior unknowns after successful metric_graph_initialize_edges. */
int metric_graph_total_interior_nodes(const Edge *edges, int num_edges);

/* Convert a local interior grid index j (1 <= j < N) to a global index. */
int metric_graph_node_index(const Edge *edge, int j);

#endif
