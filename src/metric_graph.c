#include "../include/metric_graph.h"

#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <stdio.h>

int metric_graph_initialize_edges(Edge *edges, int num_edges, int min_intervals) {
    if (edges == NULL || num_edges <= 0 || min_intervals < 1) {
        return -1;
    }

    int total = 0;
    for (int e = 0; e < num_edges; e++) {
        Edge *edge = &edges[e];
        if (!isfinite(edge->length) || !isfinite(edge->h) ||
            edge->length <= 0.0 || edge->h <= 0.0 ||
            edge->start_node < 0 || edge->end_node < 0 ||
            edge->start_node == edge->end_node) {
            fprintf(stderr, "Invalid edge %d\n", edge->edge_id);
            return -1;
        }

        double N_rounded = round(edge->length / edge->h);
        if (!isfinite(N_rounded) || N_rounded > INT_MAX) {
            fprintf(stderr, "Invalid grid size\n");
            return -1;
        }
        
        int N = (int)N_rounded;
        if (N < min_intervals) {
            printf("setting N to min_intervals of %d\n", min_intervals);
            N = min_intervals;
        }

        if (total > INT_MAX - (N - 1)) {
            fprintf(stderr, "Invalid total\n");
            return -1;
        }

        edge->N = N;
        edge->h = edge->length / N;
        edge->offset = total;
        total += N - 1;
    }
    return total;
}

int metric_graph_total_interior_nodes(const Edge *edges, int num_edges) {
    int total = 0;
    for (int e = 0; e < num_edges; e++) {
        total += edges[e].N - 1;
    }
    return total;
}

int metric_graph_node_index(const Edge *edge, int j) {
    return edge->offset + j - 1;
}
