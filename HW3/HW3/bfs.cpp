#include "bfs.h"

#include <cstdlib>
#include <omp.h>

#include "../common/graph.h"

#ifdef VERBOSE
#include "../common/CycleTimer.h"
#include <stdio.h>
#endif // VERBOSE

#include <vector>

constexpr int ROOT_NODE_ID = 0;
constexpr int NOT_VISITED_MARKER = -1;

void vertex_set_clear(VertexSet *list)
{
    list->count = 0;
}

void vertex_set_init(VertexSet *list, int count)
{
    list->max_vertices = count;
    list->vertices = new int[list->max_vertices];
    vertex_set_clear(list);
}

void vertex_set_destroy(VertexSet *list)
{
    delete[] list->vertices;
}

// Take one step of "top-down" BFS.  For each vertex on the frontier,
// follow all outgoing edges, and add all neighboring vertices to the
// new_frontier.
void top_down_step(Graph g, VertexSet *frontier, VertexSet *new_frontier, int *distances)
{
    #pragma omp parallel
    {
        std::vector<int> local_next;
        local_next.reserve(1024);

        #pragma omp for schedule(dynamic, 64)
        for (int i = 0; i < frontier->count; i++)
        {

            int node = frontier->vertices[i];

            int start_edge = g->outgoing_starts[node];
            int end_edge = (node == g->num_nodes - 1) ? g->num_edges : g->outgoing_starts[node + 1];

            // attempt to add all neighbors to the new frontier
            for (int neighbor = start_edge; neighbor < end_edge; neighbor++)
            {
                int outgoing = g->outgoing_edges[neighbor];
                
                if (distances[outgoing] != NOT_VISITED_MARKER) continue;
                if (__sync_bool_compare_and_swap(&distances[outgoing], NOT_VISITED_MARKER, distances[node] + 1))
                {
                    local_next.push_back(outgoing);
                }
            }
        }

        int n = (int)local_next.size();
        int base;
        #pragma omp atomic capture
        base = new_frontier->count += n;
        if (n) {
            std::copy(local_next.begin(), local_next.end(),
            new_frontier->vertices + (base - n));
        }
    }
}

// Implements top-down BFS.
//
// Result of execution is that, for each node in the graph, the
// distance to the root is stored in sol.distances.
void bfs_top_down(Graph graph, solution *sol)
{

    VertexSet list1;
    VertexSet list2;
    vertex_set_init(&list1, graph->num_nodes);
    vertex_set_init(&list2, graph->num_nodes);

    VertexSet *frontier = &list1;
    VertexSet *new_frontier = &list2;

    // initialize all nodes to NOT_VISITED
    for (int i = 0; i < graph->num_nodes; i++)
        sol->distances[i] = NOT_VISITED_MARKER;

    // setup frontier with the root node
    frontier->vertices[frontier->count++] = ROOT_NODE_ID;
    sol->distances[ROOT_NODE_ID] = 0;

    while (frontier->count != 0)
    {

#ifdef VERBOSE
        double start_time = CycleTimer::current_seconds();
#endif

        vertex_set_clear(new_frontier);

        top_down_step(graph, frontier, new_frontier, sol->distances);

#ifdef VERBOSE
        double end_time = CycleTimer::current_seconds();
        printf("frontier=%-10d %.4f sec\n", frontier->count, end_time - start_time);
#endif

        // swap pointers
        VertexSet *tmp = frontier;
        frontier = new_frontier;
        new_frontier = tmp;
    }

    // free memory
    vertex_set_destroy(&list1);
    vertex_set_destroy(&list2);
}

void bottom_up_step(Graph g, VertexSet *frontier, VertexSet *new_frontier, int *distances)
{   
    std::vector<char> is_frontier(g->num_nodes, 0);
    #pragma omp parallel
    {
        std::vector<int> local_next;
        local_next.reserve(1024);
        #pragma omp for schedule(static)
        for (int k = 0; k < frontier->count; ++k) {
            is_frontier[frontier->vertices[k]] = 1;
        }

        #pragma omp for schedule(dynamic, 128)
        for(int i = 0; i < g->num_nodes; i++){
            if (distances[i] != NOT_VISITED_MARKER) continue;
            int start_edge = g->incoming_starts[i];
            int end_edge = (i == g->num_nodes - 1) ? g->num_edges : g->incoming_starts[i + 1];
            for(int j = start_edge; j < end_edge; j++){
                int incoming = g->incoming_edges[j];
                if (!is_frontier[incoming]) continue;
                distances[i] = distances[incoming] + 1;
                local_next.push_back(i);
                break;
            }
        }
        int n = (int)local_next.size();
        int base;
        #pragma omp atomic capture
        base = new_frontier->count += n;
        if (n) {
            std::copy(local_next.begin(), local_next.end(),
            new_frontier->vertices + (base - n));
        }
    }

}
void bfs_bottom_up(Graph graph, solution *sol)
{
    // For PP students:
    //
    // You will need to implement the "bottom up" BFS here as
    // described in the handout.
    //
    // As a result of your code's execution, sol.distances should be
    // correctly populated for all nodes in the graph.
    //
    // As was done in the top-down case, you may wish to organize your
    // code by creating subroutine bottom_up_step() that is called in
    // each step of the BFS process.
    VertexSet list1;
    VertexSet list2;
    vertex_set_init(&list1, graph->num_nodes);
    vertex_set_init(&list2, graph->num_nodes);

    VertexSet *frontier = &list1;
    VertexSet *new_frontier = &list2;

    // initialize all nodes to NOT_VISITED
    for (int i = 0; i < graph->num_nodes; i++)
        sol->distances[i] = NOT_VISITED_MARKER;

    // setup frontier with the root node
    frontier->vertices[frontier->count++] = ROOT_NODE_ID;
    sol->distances[ROOT_NODE_ID] = 0;

    while (frontier->count != 0)
    {

    #ifdef VERBOSE
            double start_time = CycleTimer::current_seconds();
    #endif

            vertex_set_clear(new_frontier);

            bottom_up_step(graph, frontier, new_frontier, sol->distances);

    #ifdef VERBOSE
            double end_time = CycleTimer::current_seconds();
            printf("frontier=%-10d %.4f sec\n", frontier->count, end_time - start_time);
    #endif

            // swap pointers
            VertexSet *tmp = frontier;
            frontier = new_frontier;
            new_frontier = tmp;
        }

    // free memory
    vertex_set_destroy(&list1);
    vertex_set_destroy(&list2);

}

void bfs_hybrid(Graph graph, solution *sol)
{
    // For PP students:
    //
    // You will need to implement the "hybrid" BFS here as
    // described in the handout.
    VertexSet list1;
    VertexSet list2;
    vertex_set_init(&list1, graph->num_nodes);
    vertex_set_init(&list2, graph->num_nodes);

    VertexSet *frontier = &list1;
    VertexSet *new_frontier = &list2;

    // initialize all nodes to NOT_VISITED
    for (int i = 0; i < graph->num_nodes; i++)
        sol->distances[i] = NOT_VISITED_MARKER;

    // setup frontier with the root node
    frontier->vertices[frontier->count++] = ROOT_NODE_ID;
    sol->distances[ROOT_NODE_ID] = 0;

    while (frontier->count != 0)
    {

    #ifdef VERBOSE
            double start_time = CycleTimer::current_seconds();
    #endif

            vertex_set_clear(new_frontier);
            bool use_top_down = frontier->count < graph->num_nodes / 20;
            if (use_top_down) {
                top_down_step(graph, frontier, new_frontier, sol->distances);
            } else {
                bottom_up_step(graph, frontier, new_frontier, sol->distances);
            }

    #ifdef VERBOSE
            double end_time = CycleTimer::current_seconds();
            printf("frontier=%-10d %.4f sec\n", frontier->count, end_time - start_time);
    #endif

            // swap pointers
            VertexSet *tmp = frontier;
            frontier = new_frontier;
            new_frontier = tmp;
        }

    // free memory
    vertex_set_destroy(&list1);
    vertex_set_destroy(&list2);
}

void hybrid_step(Graph g, VertexSet *frontier, VertexSet *new_frontier, int *distances)
{

}