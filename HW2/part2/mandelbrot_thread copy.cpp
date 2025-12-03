#include <array>
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <thread>
#include <cstdint>
#include <immintrin.h>
#include "common/cycle_timer.h"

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

extern void mandelbrot_serial(float x0,
    float y0,
    float x1,
    float y1,
    int width,
    int height,
    int start_row,
    int num_rows,
    int max_iterations,
    int *output);

// void mandelbrot_serial_AVX512(
//     float x0, float y0,
//     float x1, float y1,
//     int width, int height,
//     int start_row, int num_rows,
//     int max_iterations, int *output)
// {
//     const int VEC = 8; // AVX2 = 8 floats
//     const __m256 four = _mm256_set1_ps(4.0f);
//     const __m256 two  = _mm256_set1_ps(2.0f);
//     const __m256i onei = _mm256_set1_epi32(1);

//     const float dx = (x1 - x0) / (float)width;
//     const float dy = (y1 - y0) / (float)height;
//     const int end_row = start_row + num_rows;

//     for (int j = start_row; j < end_row; ++j) {
//         const float yv = y0 + j * dy;
//         const __m256 y_vec = _mm256_set1_ps(yv);

//         for (int i = 0; i < width; i += VEC) {
//             float xcoords[VEC];
//             int lanes = std::min(VEC, width - i);
//             for (int k = 0; k < lanes; ++k)
//                 xcoords[k] = x0 + (i + k) * dx;
//             for (int k = lanes; k < VEC; ++k)
//                 xcoords[k] = 0.0f;

//             __m256 x_vec = _mm256_loadu_ps(xcoords);
//             __m256 z_re = x_vec;
//             __m256 z_im = y_vec;
//             __m256i iters = _mm256_setzero_si256();

//             for (int iter = 0; iter < max_iterations; ++iter) {
//                 __m256 re2 = _mm256_mul_ps(z_re, z_re);
//                 __m256 im2 = _mm256_mul_ps(z_im, z_im);
//                 __m256 mag2 = _mm256_add_ps(re2, im2);

//                 __m256 cmp = _mm256_cmp_ps(mag2, four, _CMP_LE_OQ);
//                 int mask = _mm256_movemask_ps(cmp);
//                 if (!mask) break;

//                 __m256 new_re = _mm256_sub_ps(re2, im2);
//                 __m256 new_im = _mm256_mul_ps(_mm256_mul_ps(two, z_re), z_im);

//                 z_re = _mm256_add_ps(x_vec, new_re);
//                 z_im = _mm256_add_ps(y_vec, new_im);

//                 __m256i addmask = _mm256_castps_si256(cmp);
//                 iters = _mm256_add_epi32(iters, _mm256_and_si256(addmask, onei));
//             }

//             alignas(32) int out[VEC];
//             _mm256_store_si256((__m256i*)out, iters);

//             for (int k = 0; k < lanes; ++k)
//                 output[j * width + (i + k)] = out[k];
//         }
//     }
// }

void worker_thread_start(WorkerArgs *const args)
{
    // printf("Hello world from thread %d\n", args->threadId);
    double start_time = CycleTimer::current_seconds();
    int num_threads = args->numThreads;
    int thread_id = args->threadId;

    for (int j = thread_id; j < args->height; j += num_threads) {
        mandelbrot_serial(args->x0, args->y0, args->x1, args->y1,
                               args->width, args->height,
                               j, 1, args->maxIterations, args->output);
    }

    double end_time = CycleTimer::current_seconds();
    // printf("Thread %d finished in %.4f seconds\n", args->threadId, end_time - start_time);
}

void mandelbrot_thread(int num_threads,
                       float x0, float y0, float x1, float y1,
                       int width, int height,
                       int max_iterations, int *output)
{
    static constexpr int max_threads = 32;
    if (num_threads > max_threads) {
        fprintf(stderr, "Error: Max allowed threads is %d\n", max_threads);
        exit(1);
    }

    std::array<std::thread, max_threads> workers;
    std::array<WorkerArgs, max_threads> args = {};

    for (int i = 0; i < num_threads; i++) {
        args[i].x0 = x0;
        args[i].y0 = y0;
        args[i].x1 = x1;
        args[i].y1 = y1;
        args[i].width = width;
        args[i].height = height;
        args[i].maxIterations = max_iterations;
        args[i].numThreads = num_threads;
        args[i].output = output;
        args[i].threadId = i;
    }

    for (int i = 1; i < num_threads; i++)
        workers[i] = std::thread(worker_thread_start, &args[i]);

    worker_thread_start(&args[0]);

    for (int i = 1; i < num_threads; i++)
        workers[i].join();
}
