#include "page_rank.h"

#include <cmath>
#include <cstdlib>
#include <omp.h>
#include <iostream>
#include <vector>
#include "../common/graph.h"

// page_rank --
//
// g:           graph to process (see common/graph.h)
// solution:    array of per-vertex vertex scores (length of array is num_nodes(g))
// damping:     page-rank algorithm's damping parameter
// convergence: page-rank algorithm's convergence threshold
//
void page_rank(Graph g, double *solution, double damping, double convergence)
{

    // initialize vertex weights to uniform probability. Double
    // precision scores are used to avoid underflow for large graphs
    int nnodes = num_nodes(g);
    double equal_prob = 1.0 / nnodes;
    double *score_new = new double[nnodes];
    double *score_old = new double[nnodes];
    for (int i = 0; i < nnodes; ++i)
    {
      score_new[i] = equal_prob;
      score_old[i] = equal_prob;
    }
    // 預先計算出度並收集懸掛節點
    std::vector<int> outdeg(nnodes);
    std::vector<int> dangling_nodes;
    dangling_nodes.reserve(nnodes);
    for (int v = 0; v < nnodes; ++v) {
      int d = outgoing_size(g, v);
      outdeg[v] = d;
      if (d == 0) dangling_nodes.push_back(v);
    }

    bool converged = false;
    while (!converged) {
      double dangling_sum = 0.0;
      double global_diff = 0.0;
      double base;
      #pragma omp parallel
      {
        // 1) 懸掛質量：只遍歷懸掛節點
        #pragma omp for reduction(+:dangling_sum) schedule(static)
        for (int idx = 0; idx < (int)dangling_nodes.size(); ++idx) {
          dangling_sum += score_old[dangling_nodes[idx]];
        }

        // 2) 主計算與 diff
        
        #pragma omp single
        {
          base = (1.0 - damping) / nnodes + damping * (dangling_sum / nnodes);
        }

        #pragma omp for reduction(+:global_diff) schedule(static)
        for(int vi = 0; vi < nnodes; vi++){
          double s = base;
          const Vertex *in_begin = incoming_begin(g, vi);
          const Vertex *in_end   = incoming_end(g, vi);
          for (const Vertex *p = in_begin; p != in_end; ++p) {
            int vj_node = *p;
            int d = outdeg[vj_node];
            if(d > 0){
              s += damping * (score_old[vj_node] / d);
            }
          }
          global_diff += std::fabs(s - score_old[vi]);
          score_new[vi] = s;
        }
      }

      // 3) 檢查收斂並交換指標
      converged = (global_diff < convergence);
      std::swap(score_old, score_new);
  }
  
  for (int i = 0; i < nnodes; i++) {
    solution[i] = score_old[i];
  }
  delete [] score_new;
  delete [] score_old;
    /*
       For PP students: Implement the page rank algorithm here.  You
       are expected to parallelize the algorithm using openMP.  Your
       solution may need to allocate (and free) temporary arrays.

       Basic page rank pseudocode is provided below to get you started:

       // initialization: see example code above
       score_old[vi] = 1/nnodes;

       while (!converged) {

         // compute score_new[vi] for all nodes vi:
         score_new[vi] = sum over all nodes vj reachable from incoming edges
                            { score_old[vj] / number of edges leaving vj  }
         score_new[vi] = (damping * score_new[vi]) + (1.0-damping) / nnodes;

         score_new[vi] += sum over all nodes v in graph with no outgoing edges
                            { damping * score_old[v] / nnodes }

         // compute how much per-node scores have changed
         // quit once algorithm has converged

         global_diff = sum over all nodes vi { abs(score_new[vi] - score_old[vi]) };
         converged = (global_diff < convergence)
       }

     */
}

