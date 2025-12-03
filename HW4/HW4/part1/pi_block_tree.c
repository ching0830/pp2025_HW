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

    // TODO: binary tree redunction
    int step = 1;
    while (step < world_size)
    {
        if (world_rank % (2 * step) == 0)
        {
            if (world_rank + step < world_size)
            {
                long long int recv_count;
                MPI_Status status;
                MPI_Recv(&recv_count, 1, MPI_LONG_LONG_INT, world_rank + step, 0, MPI_COMM_WORLD, &status);
                count += recv_count;
            }
        }
        else if (world_rank % (2 * step) == step)
        {
            MPI_Send(&count, 1, MPI_LONG_LONG_INT, world_rank - step, 0, MPI_COMM_WORLD);
            break;
        }
        step *= 2;
    }

    if (world_rank == 0)
    {
        // TODO: PI result
        pi_result = 4.0 * count / tosses;

        // --- DON'T TOUCH ---
        double end_time = MPI_Wtime();
        printf("%lf\n", pi_result);
        printf("MPI running time: %lf Seconds\n", end_time - start_time);
        // ---
    }

    MPI_Finalize();
    return 0;
}
