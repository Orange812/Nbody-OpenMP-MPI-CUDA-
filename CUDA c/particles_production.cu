%%writefile particles_cuda.cu

#include <stdio.h>          
#include <stdlib.h>          
#include <cuda_runtime.h>    
#include <curand_kernel.h>  
#include <curand.h>          

// 定义粒子结构体
typedef struct {
    float mass;    // 质量
    float x, y, z; // 位置坐标
    float vx, vy, vz; // 速度分量
} Particle;

// 内核函数，用于在GPU上随机化粒子
__global__ void randomizeParticlesKernel(Particle *particles, int n, unsigned int seed) {
    int i = blockIdx.x * blockDim.x + threadIdx.x; // 计算全局线程索引

    if (i < n) {
        curandState state;
        curand_init(seed, i, 0, &state); // 初始化CURAND状态

        for (int j = 0; j < 100000; ++j) {  // 增加每个线程的计算量
            particles[i].mass = 2.0;
            particles[i].x = 2.0f * curand_uniform(&state) - 1.0f;
            particles[i].y = 2.0f * curand_uniform(&state) - 1.0f;
            particles[i].z = 2.0f * curand_uniform(&state) - 1.0f;
            particles[i].vx = 2.0f * curand_uniform(&state) - 1.0f;
            particles[i].vy = 2.0f * curand_uniform(&state) - 1.0f;
            particles[i].vz = 2.0f * curand_uniform(&state) - 1.0f;
        }
    }
}

// 外部C函数，用于运行CUDA代码
extern "C" void run_cuda_code(int num_particles, Particle *particles, int threads_per_block, int *max_threads, int *block_size) {
    Particle *d_particles;

    // 为粒子分配设备内存
    cudaMalloc((void**)&d_particles, num_particles * sizeof(Particle));

    // 在GPU上随机化粒子
    int blocks_per_grid = (num_particles + threads_per_block - 1) / threads_per_block;
    unsigned int seed = 0; // 随机数生成的种子

    randomizeParticlesKernel<<<blocks_per_grid, threads_per_block>>>(d_particles, num_particles, seed);

    // 将结果复制回主机
    cudaMemcpy(particles, d_particles, num_particles * sizeof(Particle), cudaMemcpyDeviceToHost);

    // 释放设备内存
    cudaFree(d_particles);

    // 设置最大线程数和块大小
    *max_threads = blocks_per_grid * threads_per_block;
    *block_size = blocks_per_grid;
}

// 包装函数，用于获取每个块的最大线程数
extern "C" int get_max_threads_wrapper() {
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    return prop.maxThreadsPerBlock;
}
