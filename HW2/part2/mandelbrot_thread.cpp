#include <array>
#include <thread>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <algorithm>

extern void mandelbrot_serial(float x0,
                              float y0,
                              float x1,
                              float y1,
                              int width,
                              int height,
                              int start_row,
                              int total_rows,
                              int max_iterations,
                              int *output);

struct WorkerArgs {
    float x0, x1;
    float y0, y1;
    unsigned int width;
    unsigned int height;
    int maxIterations;
    int *output;      
    int threadId;
    int numThreads;
};



static void worker_thread_start(WorkerArgs *const args) {
    const int tid = args->threadId;
    const int T   = args->numThreads;
    const int H   = static_cast<int>(args->height);

    for (int start = tid * kBlockRows; start < H; start += kBlockRows * T) {
        const int rows = std::min(kBlockRows, H - start);
        mandelbrot_serial(args->x0, args->y0, args->x1, args->y1,
                          args->width, args->height,
                          start, rows,
                          args->maxIterations, args->output);
    }
}

void mandelbrot_thread(int num_threads,
                       float x0,
                       float y0,
                       float x1,
                       float y1,
                       int width,
                       int height,
                       int max_iterations,
                       int *output)
{
    static constexpr int kMaxThreads = 32;
    if (num_threads < 1 || num_threads > kMaxThreads) {
        std::fprintf(stderr, "Error: num_threads must be in [1, %d]\n", kMaxThreads);
        std::exit(1);
    }

    std::array<std::thread, kMaxThreads> workers;
    std::array<WorkerArgs, kMaxThreads> args = {};

    for (int i = 0; i < num_threads; ++i) {
        args[i].x0 = x0; args[i].x1 = x1;
        args[i].y0 = y0; args[i].y1 = y1;
        args[i].width  = width;
        args[i].height = height;
        args[i].maxIterations = max_iterations;
        args[i].output = output;
        args[i].threadId = i;
        args[i].numThreads = num_threads;
    }

    for (int i = 1; i < num_threads; ++i)
        workers[i] = std::thread(worker_thread_start, &args[i]);

    worker_thread_start(&args[0]);

    for (int i = 1; i < num_threads; ++i)
        workers[i].join();
}
