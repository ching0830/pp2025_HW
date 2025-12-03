#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

int main(int argc, char **argv)
{
    // --- DON'T TOUCH ---
    MPI_Init(&argc, &argv);
    double start_time = MPI_Wtime();
    double pi_result;
    long long int tosses = atoi(argv[1]);
    int world_rank, world_size;
    // ---

    MPI_Win win;
    long long int *total_count = NULL;

    // TODO: MPI init
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);

    long long int num_iter = tosses / world_size;
    long long int count = 0;
    unsigned int seed = (unsigned int)(world_rank * time(NULL));

    // Monte Carlo calculation
    for (long long int i = 0; i < num_iter; i++)
    {
        double x = (double)rand_r(&seed) / RAND_MAX;
        double y = (double)rand_r(&seed) / RAND_MAX;
        if (x * x + y * y <= 1.0)
        {
            count++;
        }
    }

    if (world_rank == 0)
    {
        // Main
        MPI_Alloc_mem(sizeof(long long int), MPI_INFO_NULL, (void *)&total_count);
        *total_count = count;

        MPI_Win_create(total_count, sizeof(long long int), sizeof(long long int), MPI_INFO_NULL, MPI_COMM_WORLD, &win);
    }
    else
    {
        // Workers
        MPI_Win_create(NULL, 0, 1, MPI_INFO_NULL, MPI_COMM_WORLD, &win);
    }

    // Synchronize: start access epoch
    MPI_Win_fence(0, win);

    if (world_rank > 0)
    {
        // Workers accumulate their counts
        MPI_Accumulate(&count, 1, MPI_LONG_LONG_INT, 0, 0, 1, MPI_LONG_LONG_INT, MPI_SUM, win);
    }

    // Synchronize: end access epoch
    MPI_Win_fence(0, win);

    if (world_rank == 0)
    {
        pi_result = 4.0 * (*total_count) / tosses;
        MPI_Free_mem(total_count);
    }

    MPI_Win_free(&win);

    if (world_rank == 0)
    {
        // TODO: handle PI result

        // --- DON'T TOUCH ---
        double end_time = MPI_Wtime();
        printf("%lf\n", pi_result);
        printf("MPI running time: %lf Seconds\n", end_time - start_time);
        // ---
    }

    MPI_Finalize();
    return 0;
}
