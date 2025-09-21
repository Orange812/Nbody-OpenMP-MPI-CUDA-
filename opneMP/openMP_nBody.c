#include <omp.h>     
#include <math.h>    
#include <stdio.h>   
#include <stdlib.h>  
#include <time.h>    
#include <limits.h> 
#include <errno.h>   

#define SOFTENING 1e-9f  // 定义一个非常小的值，用于防止除零错误

/* 实现n体问题的模拟
   使用OpenMP任务的并行版本 */

typedef struct {
    float mass;    // 质量
    float x, y, z; // 位置坐标
    float vx, vy, vz; // 速度分量
} Particle;

/* 函数声明 */
int convertStringToInt(char* str);
void bodyForce(Particle* p, float dt, int n);

int main(int argc, char* argv[]) {

    if (argc < 3) {
        printf("Usage: %s <num_particles> <num_threads>\n", argv[0]); // 检查命令行参数的数量
        exit(EXIT_FAILURE);
    }

    int nBodies = convertStringToInt(argv[1]); // 从命令行参数转换粒子数量
    int numThreads = convertStringToInt(argv[2]); // 从命令行参数转换线程数量

    const float dt = 0.01f; // 时间步长
    const int nIters = 10;  // 仿真迭代次数

    omp_set_num_threads(numThreads); // 设置OpenMP线程数

    double startTotal = omp_get_wtime(); // 记录总的开始时间
    Particle* particles = (Particle*)malloc(nBodies * sizeof(Particle)); // 为粒子分配内存

    FILE* fileRead = fopen("particles.txt", "r"); // 打开文件以读取粒子数据
    if (fileRead == NULL) {
        /* 无法打开文件 */
        printf("\nUnable to open the file.\n");
        exit(EXIT_FAILURE);
    }

    int particlesRead = fread(particles, sizeof(Particle) * nBodies, 1, fileRead); // 从文件中读取粒子数据
    if (particlesRead == 0) {
        /* 读取的粒子数量大于文件中的粒子数量 */
        printf("ERROR: The number of particles to read is greater than the number of particles in the file\n");
        exit(EXIT_FAILURE);
    }
    fclose(fileRead); // 关闭文件

    for (int iter = 1; iter <= nIters; iter++) {
        double startIter = omp_get_wtime(); // 记录每次迭代的开始时间

        #pragma omp parallel for
        for (int i = 0; i < nBodies; i++) {
            float Fx = 0.0f;
            float Fy = 0.0f;
            float Fz = 0.0f;

            for (int j = 0; j < nBodies; j++) {
                if (i != j) {
                    float dx = particles[j].x - particles[i].x;
                    float dy = particles[j].y - particles[i].y;
                    float dz = particles[j].z - particles[i].z;
                    float distSqr = dx * dx + dy * dy + dz * dz + SOFTENING;
                    float invDist = 1.0f / sqrtf(distSqr);
                    float invDist3 = invDist * invDist * invDist;

                    Fx += dx * invDist3;
                    Fy += dy * invDist3;
                    Fz += dz * invDist3;
                }
            }

            // 更新内循环后的速度
            particles[i].vx += dt * Fx;
            particles[i].vy += dt * Fy;
            particles[i].vz += dt * Fz;
        }

        #pragma omp parallel for
        for (int i = 0; i < nBodies; i++) {
            // 通过积分更新位置
            particles[i].x += particles[i].vx * dt;
            particles[i].y += particles[i].vy * dt;
            particles[i].z += particles[i].vz * dt;
        }

        double endIter = omp_get_wtime() - startIter; // 计算每次迭代的持续时间
        printf("Iteration %d of %d completed in %f seconds\n", iter, nIters, endIter);
    }

    double endTotal = omp_get_wtime(); // 记录总的结束时间
    double totalTime = endTotal - startTotal; // 计算总时间
    double avgTime = totalTime / (double)(nIters); // 计算平均每次迭代的时间
    printf("\nAvg iteration time: %f seconds\n", avgTime);
    printf("Total time: %f seconds\n", totalTime);
    printf("Number of particles: %d\n", nBodies);
    printf("Number of threads used: %d\n", numThreads);

    FILE* fileWrite = fopen("openmp_output.txt", "w"); // 将输出写入文件以评估正确性
    if (fileWrite != NULL) {
        fwrite(particles, sizeof(Particle) * nBodies, 1, fileWrite);
        fclose(fileWrite);
    }

    free(particles); // 释放内存
}

/* 从字符串转换为整数 */
int convertStringToInt(char* str) {
    char* endptr;
    long val;
    errno = 0;  // 区分调用后的成功/失败

    val = strtol(str, &endptr, 10); // 将字符串转换为长整数

    /* 检查可能的错误 */
    if ((errno == ERANGE && (val == LONG_MAX || val == LONG_MIN)) || (errno != 0 && val == 0)) {
        perror("strtol");
        exit(EXIT_FAILURE);
    }

    if (endptr == str) {
        fprintf(stderr, "No digits were found\n");
        exit(EXIT_FAILURE);
    }

    /* 如果到达这里，说明strtol()已成功转换一个数字 */
    return (int)val;
}
