#include <mpi.h>
#include <cstdlib>
#include <cstring>

void construct_matrices(
    int n, int m, int l, const int *a_mat, const int *b_mat, int **a_mat_ptr, int **b_mat_ptr)
{
    /* TODO: The data is stored in a_mat and b_mat.
     * You need to allocate memory for a_mat_ptr and b_mat_ptr,
     * and copy the data from a_mat and b_mat to a_mat_ptr and b_mat_ptr, respectively.
     * You can use any size and layout you want if they provide better performance.
     * Unambitiously copying the data is also acceptable.
     *
     * The matrix multiplication will be performed on a_mat_ptr and b_mat_ptr.
     */
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    // Broadcast matrix dimensions first (only rank 0 has valid values)
    int dims[3] = {n, m, l};
    MPI_Bcast(dims, 3, MPI_INT, 0, MPI_COMM_WORLD);
    int n_bcast = dims[0];
    int m_bcast = dims[1];
    int l_bcast = dims[2];

    // Allocate memory for matrix A (row-major, n x m)
    *a_mat_ptr = (int *)malloc(n_bcast * m_bcast * sizeof(int));
    
    // Allocate memory for matrix B (transpose to row-major, m x l)
    // Original b_mat is stored as b_mat[x * m + y] which is column-major
    // We transpose it to row-major for better cache performance
    *b_mat_ptr = (int *)malloc(m_bcast * l_bcast * sizeof(int));

    if (rank == 0)
    {
        // Copy matrix A (already in row-major)
        if (a_mat != nullptr)
        {
            memcpy(*a_mat_ptr, a_mat, n_bcast * m_bcast * sizeof(int));
        }

        // Transpose matrix B from column-major to row-major
        // Original: b_mat[x * m + y] where x is column index, y is row index
        // Target: b_mat_ptr[y * l + x] where y is row index, x is column index
        if (b_mat != nullptr)
        {
            for (int y = 0; y < m_bcast; y++)
            {
                for (int x = 0; x < l_bcast; x++)
                {
                    (*b_mat_ptr)[y * l_bcast + x] = b_mat[x * m_bcast + y];
                }
            }
        }
    }

    // Broadcast matrix A (n * m elements)
    MPI_Bcast(*a_mat_ptr, n_bcast * m_bcast, MPI_INT, 0, MPI_COMM_WORLD);
    
    // Broadcast matrix B (m * l elements)
    MPI_Bcast(*b_mat_ptr, m_bcast * l_bcast, MPI_INT, 0, MPI_COMM_WORLD);
}

void matrix_multiply(
    const int n, const int m, const int l, const int * a_mat, const int *b_mat, int *out_mat)
{
    /* TODO: Perform matrix multiplication on a_mat and b_mat. Which are the matrices you've
     * constructed. The result should be stored in out_mat, which is a continuous memory placing n *
     * l elements of int. You need to make sure rank 0 receives the result.
     */
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    // Calculate rows per process
    int rows_per_process = n / size;
    int remainder = n % size;
    
    // Determine which rows this process should compute
    int start_row = rank * rows_per_process + (rank < remainder ? rank : remainder);
    int end_row = start_row + rows_per_process + (rank < remainder ? 1 : 0);
    int local_rows = end_row - start_row;

    int *local_out = (int *)calloc(local_rows * l, sizeof(int));

    const int TILE_SIZE = 32;
    const int UNROLL_FACTOR = 4;  // Loop unrolling factor

    // Pre-compute stride for B matrix access
    const int b_stride = l;

    // Compute local rows: C[i][j] = sum(k=0 to m-1) A[i][k] * B[k][j]
    for (int i = 0; i < local_rows; i++)
    {
        int global_i = start_row + i;
        const int *a_row = &a_mat[global_i * m];
        int *out_row = &local_out[i * l];
        
        for (int kk = 0; kk < m; kk += TILE_SIZE)
        {
            int k_end = (kk + TILE_SIZE < m) ? kk + TILE_SIZE : m;
            for (int jj = 0; jj < l; jj += TILE_SIZE)
            {
                int j_end = (jj + TILE_SIZE < l) ? jj + TILE_SIZE : l;
                
                // Process tile: compute C[i][j] for j in [jj, j_end) using k in [kk, k_end)
                for (int j = jj; j < j_end; j++)
                {
                    int sum = out_row[j];
                    
                    int k = kk;
                    int k_unroll_end = k_end - (UNROLL_FACTOR - 1);
                    
                    for (; k < k_unroll_end; k += UNROLL_FACTOR)
                    {
                        // Use local variables to reduce memory access
                        int a0 = a_row[k];
                        int a1 = a_row[k + 1];
                        int a2 = a_row[k + 2];
                        int a3 = a_row[k + 3];
                        
                        int b0 = b_mat[k * b_stride + j];
                        int b1 = b_mat[(k + 1) * b_stride + j];
                        int b2 = b_mat[(k + 2) * b_stride + j];
                        int b3 = b_mat[(k + 3) * b_stride + j];
                        
                        sum += a0 * b0;
                        sum += a1 * b1;
                        sum += a2 * b2;
                        sum += a3 * b3;
                    }
                    
                    // Handle remaining elements
                    for (; k < k_end; k++)
                    {
                        sum += a_row[k] * b_mat[k * b_stride + j];
                    }
                    
                    out_row[j] = sum;
                }
            }
        }
    }

    // Gather results to rank 0
    int *recvcounts = nullptr;
    int *displs = nullptr;
    
    if (rank == 0)
    {
        recvcounts = (int *)malloc(size * sizeof(int));
        displs = (int *)malloc(size * sizeof(int));
        
        for (int i = 0; i < size; i++)
        {
            int i_start = i * rows_per_process + (i < remainder ? i : remainder);
            int i_end = i_start + rows_per_process + (i < remainder ? 1 : 0);
            recvcounts[i] = (i_end - i_start) * l;
            displs[i] = i_start * l;
        }
    }

    MPI_Gatherv(local_out, local_rows * l, MPI_INT,
                out_mat, recvcounts, displs, MPI_INT,
                0, MPI_COMM_WORLD);

    if (rank == 0)
    {
        free(recvcounts);
        free(displs);
    }

    free(local_out);
}

void destruct_matrices(int *a_mat, int *b_mat)
{
    /* TODO */
    if (a_mat != nullptr)
    {
        free(a_mat);
    }
    if (b_mat != nullptr)
    {
        free(b_mat);
    }
}

