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

    // TODO: use MPI_Gather
    long long int *all_counts = NULL;
    if (world_rank == 0)
    {
        all_counts = (long long int *)malloc(world_size * sizeof(long long int));
    }
    MPI_Gather(&count, 1, MPI_LONG_LONG_INT, all_counts, 1, MPI_LONG_LONG_INT, 0, MPI_COMM_WORLD);

    if (world_rank == 0)
    {
        // TODO: PI result
        long long int total_count = 0;
        for (int i = 0; i < world_size; i++)
        {
            total_count += all_counts[i];
        }
        pi_result = 4.0 * total_count / tosses;
        free(all_counts);

        // --- DON'T TOUCH ---
        double end_time = MPI_Wtime();
        printf("%lf\n", pi_result);
        printf("MPI running time: %lf Seconds\n", end_time - start_time);
        // ---
    }

    MPI_Finalize();
    return 0;
}
