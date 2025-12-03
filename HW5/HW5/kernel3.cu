#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda.h>

__global__ void mandel_kernel(float lower_x, float lower_y, float step_x, float step_y, 
                               int *output, size_t pitch, int res_x, int res_y, int max_iterations)
{
    const int TILE_SIZE = 2;
    
    int base_x = (blockIdx.x * blockDim.x + threadIdx.x) * TILE_SIZE;
    int base_y = (blockIdx.y * blockDim.y + threadIdx.y) * TILE_SIZE;
    
    for (int dy = 0; dy < TILE_SIZE; dy++)
    {
        int y = base_y + dy;
        if (y >= res_y)
            break;
            
        int *row = (int*)((char*)output + y * pitch);
        
        for (int dx = 0; dx < TILE_SIZE; dx++)
        {
            int x = base_x + dx;
            if (x >= res_x)
                break;
            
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
            
            row[x] = i;
        }
    }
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
    
    int *host_output;
    cudaHostAlloc((void**)&host_output, res_x * res_y * sizeof(int), cudaHostAllocDefault);
    
    size_t pitch;
    int *device_output;
    cudaMallocPitch((void**)&device_output, &pitch, res_x * sizeof(int), res_y);
    
    const int TILE_SIZE = 2;
    dim3 blockSize(8, 8);
    dim3 gridSize((res_x + blockSize.x * TILE_SIZE - 1) / (blockSize.x * TILE_SIZE), 
                  (res_y + blockSize.y * TILE_SIZE - 1) / (blockSize.y * TILE_SIZE));
    
    mandel_kernel<<<gridSize, blockSize>>>(lower_x, lower_y, step_x, step_y, 
                                           device_output, pitch, res_x, res_y, max_iterations);
    
    cudaDeviceSynchronize();
    
    cudaMemcpy2D(host_output, res_x * sizeof(int), 
                 device_output, pitch, 
                 res_x * sizeof(int), res_y, 
                 cudaMemcpyDeviceToHost);
    
    memcpy(img, host_output, res_x * res_y * sizeof(int));
    
    cudaFreeHost(host_output);
    cudaFree(device_output);
}
