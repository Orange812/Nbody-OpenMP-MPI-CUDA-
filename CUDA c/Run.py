import ctypes  
import numpy as np  
import time  

# 加载共享库
particles_cuda = ctypes.CDLL('./particles_cuda.so')

# 设置run_cuda_code函数的参数类型
particles_cuda.run_cuda_code.argtypes = [
    ctypes.c_int,  # 整数类型，表示粒子数量
    np.ctypeslib.ndpointer(dtype=np.dtype([('mass', np.float32), ('x', np.float32), ('y', np.float32), ('z', np.float32), ('vx', np.float32), ('vy', np.float32), ('vz', np.float32)]), ndim=1, flags='C_CONTIGUOUS'),  # 粒子数据数组
    ctypes.c_int,  # 每个块中的线程数
    ctypes.POINTER(ctypes.c_int),  # 最大线程数（输出）
    ctypes.POINTER(ctypes.c_int)   # 块大小（输出）
]

# 定义粒子数量
num_particles = 10000

# 初始化变量以存储输出值
max_threads = ctypes.c_int()
block_size = ctypes.c_int()

# 选择每个块中的线程数（根据需要调整）
threads_per_block = 256

# 创建一个数组以存储粒子数据
particles = np.empty((num_particles,), dtype=np.dtype([('mass', np.float32), ('x', np.float32), ('y', np.float32), ('z', np.float32), ('vx', np.float32), ('vy', np.float32), ('vz', np.float32)]))

# 通过不同的线程数和每个线程处理的粒子数进行循环
for threads_per_block in [128, 256, 512, 1024]:
    for particles_per_thread in [1, 2, 4]:
        # 记录开始时间
        start_time = time.time()
        num_particles_per_block = threads_per_block * particles_per_thread
        blocks_per_grid = (num_particles + num_particles_per_block - 1) // num_particles_per_block

        particles_cuda.run_cuda_code(
            num_particles, particles, threads_per_block, ctypes.byref(max_threads), ctypes.byref(block_size)
        )

        # 打印相关信息
        print(f"Threads per Block: {threads_per_block}")
        print(f"Particles per Thread: {particles_per_thread}")
        print(f"Number of Particles Generated: {num_particles}")
        print(f"Number of Threads Used: {max_threads.value}")
        print(f"Block Size: {block_size.value}")
        
        # 将输出保存到文本文件
        output_filename = 'particle_output.txt'
        np.savetxt(output_filename, particles, fmt='%f', header='mass x y z vx vy vz', comments='')

        # 记录结束时间
        end_time = time.time()

        # 计算消耗的时间
        elapsed_time = end_time - start_time

        print(f"Elapsed Time for Generation: {elapsed_time} seconds")
        print()

# 打印确认消息
print(f"\nParticle data saved to {output_filename}")
