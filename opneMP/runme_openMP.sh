#!/bin/bash

OUTPUT_FILE="openMP_results.txt"  # 定义输出文件名称
PROGRAM_NAME="openMP"             # 定义程序名称

# 清除已有的输出文件
if [ -e "$OUTPUT_FILE" ]; then
    rm "$OUTPUT_FILE"             # 如果输出文件存在，则删除
fi

# 编译程序
gcc -o "$PROGRAM_NAME" openMP_nBody.c -lm -fopenmp  # 使用gcc编译程序，启用OpenMP

# 通过不同线程数进行循环
for numThreads in 2 4 8 16; do
    echo "Running with $numThreads threads"  # 输出当前使用的线程数
    
    # 通过不同粒子数进行循环
    for nParticles in {1000..10000..1000}; do
        echo "  Running with $nParticles particles"  # 输出当前使用的粒子数
        
        # 运行程序并将输出附加到结果文件中
        OMP_NUM_THREADS=$numThreads ./"$PROGRAM_NAME" "$nParticles" "$numThreads" >> "$OUTPUT_FILE"
        
        echo "--------------------------------------------------------" >> "$OUTPUT_FILE"  # 分隔每次运行的输出
    done
    echo "--------------------------------------------------------" >> "$OUTPUT_FILE"  # 分隔不同线程数的输出
done

echo "OpenMP runs completed."  # 输出所有运行完成的信息
