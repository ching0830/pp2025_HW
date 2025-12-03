#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda.h>

__global__ __launch_bounds__(256) 
void mandel_kernel(float lower_x, float lower_y, float step_x, float step_y, 
                   int * __restrict__ output, int res_x, int res_y, int max_iterations)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (x >= res_x || y >= res_y) return;
    
    float c_re = lower_x + x * step_x;
    float c_im = lower_y + y * step_y;
    float z_re = c_re, z_im = c_im;
    
    float z_re_sq = z_re * z_re;
    float z_im_sq = z_im * z_im;
    int i = 0;
    
    #define ITER { \
        z_im = 2.f * z_re * z_im + c_im; \
        z_re = z_re_sq - z_im_sq + c_re; \
        z_re_sq = z_re * z_re; \
        z_im_sq = z_im * z_im; \
    }
    
    int limit = max_iterations - 15;
    while (i < limit)
    {
        if (z_re_sq + z_im_sq > 4.f) goto done; ITER
        if (z_re_sq + z_im_sq > 4.f) { i += 1; goto done; } ITER
        if (z_re_sq + z_im_sq > 4.f) { i += 2; goto done; } ITER
        if (z_re_sq + z_im_sq > 4.f) { i += 3; goto done; } ITER
        if (z_re_sq + z_im_sq > 4.f) { i += 4; goto done; } ITER
        if (z_re_sq + z_im_sq > 4.f) { i += 5; goto done; } ITER
        if (z_re_sq + z_im_sq > 4.f) { i += 6; goto done; } ITER
        if (z_re_sq + z_im_sq > 4.f) { i += 7; goto done; } ITER
        if (z_re_sq + z_im_sq > 4.f) { i += 8; goto done; } ITER
        if (z_re_sq + z_im_sq > 4.f) { i += 9; goto done; } ITER
        if (z_re_sq + z_im_sq > 4.f) { i += 10; goto done; } ITER
        if (z_re_sq + z_im_sq > 4.f) { i += 11; goto done; } ITER
        if (z_re_sq + z_im_sq > 4.f) { i += 12; goto done; } ITER
        if (z_re_sq + z_im_sq > 4.f) { i += 13; goto done; } ITER
        if (z_re_sq + z_im_sq > 4.f) { i += 14; goto done; } ITER
        if (z_re_sq + z_im_sq > 4.f) { i += 15; goto done; } ITER
        i += 16;
    }
    
    #undef ITER
    
    while (i < max_iterations && z_re_sq + z_im_sq <= 4.f)
    {
        z_im = 2.f * z_re * z_im + c_im;
        z_re = z_re_sq - z_im_sq + c_re;
        z_re_sq = z_re * z_re;
        z_im_sq = z_im * z_im;
        ++i;
    }
    
done:
    output[y * res_x + x] = i;
}

void host_fe(float upper_x, float upper_y, float lower_x, float lower_y,
             int *img, int res_x, int res_y, int max_iterations)
{
    float step_x = (upper_x - lower_x) / (float)res_x;
    float step_y = (upper_y - lower_y) / (float)res_y;
    
    int *device_output;
    size_t size = res_x * res_y * sizeof(int);
    cudaMalloc((void**)&device_output, size);
    
    dim3 blockSize(16, 16);
    dim3 gridSize((res_x + blockSize.x - 1) / blockSize.x, 
                  (res_y + blockSize.y - 1) / blockSize.y);
    
    mandel_kernel<<<gridSize, blockSize>>>(lower_x, lower_y, step_x, step_y, 
                                           device_output, res_x, res_y, max_iterations);
    
    cudaMemcpy(img, device_output, size, cudaMemcpyDeviceToHost);
    cudaFree(device_output);
}
