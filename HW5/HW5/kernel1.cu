#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda.h>

__global__ void mandel_kernel(float lower_x, float lower_y, float step_x, float step_y, 
                               int *output, int res_x, int res_y, int max_iterations)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (x >= res_x || y >= res_y)
        return;
    
    float c_re = lower_x + x * step_x;
    float c_im = lower_y + y * step_y;
    
    float z_re = c_re, z_im = c_im;
    int i;
    for (i = 0; i < max_iterations; ++i)
    {
        if (z_re * z_re + z_im * z_im > 4.f)
            break;
        
        float new_re = (z_re * z_re) - (z_im * z_im);
        float new_im = 2.f * z_re * z_im;
        z_re = c_re + new_re;
        z_im = c_im + new_im;
    }
    
    output[y * res_x + x] = i;
}

void host_fe(float upper_x,
             float upper_y,
             float lower_x,
             float lower_y,
             int *img,
             int res_x,
             int res_y,
             int max_iterations)
{
    float step_x = (upper_x - lower_x) / (float)res_x;
    float step_y = (upper_y - lower_y) / (float)res_y;
    
    int *host_output = new int[res_x * res_y];
    
    int *device_output;
    cudaMalloc((void**)&device_output, res_x * res_y * sizeof(int));
    
    dim3 blockSize(16, 16);
    dim3 gridSize((res_x + blockSize.x - 1) / blockSize.x, 
                  (res_y + blockSize.y - 1) / blockSize.y);
    
    mandel_kernel<<<gridSize, blockSize>>>(lower_x, lower_y, step_x, step_y, 
                                           device_output, res_x, res_y, max_iterations);
    
    cudaDeviceSynchronize();
    
    cudaMemcpy(host_output, device_output, res_x * res_y * sizeof(int), cudaMemcpyDeviceToHost);
    
    memcpy(img, host_output, res_x * res_y * sizeof(int));
    
    delete[] host_output;
    cudaFree(device_output);
}
