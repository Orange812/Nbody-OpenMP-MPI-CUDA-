# N-Body Simulation: Parallel Computing Implementation

A comprehensive implementation of the N-body gravitational simulation problem using multiple parallel computing paradigms: Sequential, OpenMP, MPI, Hybrid MPI+OpenMP, and CUDA. This project demonstrates various approaches to parallelizing computationally intensive scientific simulations.

## 🚀 Project Overview

The N-body problem is a classic computational physics challenge that simulates the gravitational interactions between N particles in space. This project implements five different approaches to solve this problem, showcasing the evolution from sequential to highly parallel implementations.

### Key Features

- **Multiple Parallel Paradigms**: Sequential, OpenMP, MPI, Hybrid MPI+OpenMP, and CUDA implementations
- **Performance Benchmarking**: Comprehensive timing and performance analysis
- **Scalability Testing**: Support for different particle counts (1,000 to 10,000) and thread/process configurations
- **Cross-Platform Compatibility**: Works on Linux, macOS, and Windows systems
- **Memory Optimization**: Efficient memory management and data structures
- **Result Validation**: Output comparison between different implementations

## 📁 Project Structure

```
nBody/
├── sequential/              # Sequential implementation
│   ├── sequential_nBody.c
│   ├── runme_sequential.sh
│   └── sequential_output.txt
├── opneMP/                  # OpenMP implementation
│   ├── openMP_nBody.c
│   ├── runme_openMP.sh
│   └── openMP_results.txt
├── mpi/                     # MPI implementation
│   ├── mpi_nBody.c
│   ├── runme_mpi.sh
│   └── parallel_output.txt
├── mpi_openmp/              # Hybrid MPI+OpenMP implementation
│   ├── mpi_openmp_nBody.c
│   ├── runme_mpi.sh
│   └── mpi_results.txt
├── CUDA c/                  # CUDA implementation
│   ├── cuda_simulation_modified.cu
│   ├── particles_production.cu
│   ├── Save.cu
│   └── Run.py
└── README.md
```

## 🔧 Implementation Details

### 1. Sequential Implementation
- **File**: `sequential/sequential_nBody.c`
- **Complexity**: O(N²) per iteration
- **Features**: 
  - Direct force calculation between all particle pairs
  - Softening parameter to prevent division by zero
  - File I/O for particle data persistence

### 2. OpenMP Implementation
- **File**: `opneMP/openMP_nBody.c`
- **Parallelization**: Shared-memory parallelization using OpenMP directives
- **Features**:
  - `#pragma omp parallel for` for force calculations
  - `#pragma omp parallel for` for position updates
  - Configurable thread count via command line
  - High-resolution timing with `omp_get_wtime()`

### 3. MPI Implementation
- **File**: `mpi/mpi_nBody.c`
- **Parallelization**: Distributed-memory parallelization using MPI
- **Features**:
  - Domain decomposition for particle distribution
  - MPI collective operations (Bcast, Gatherv)
  - Custom MPI data type for particle structures
  - Load balancing across processes

### 4. Hybrid MPI+OpenMP Implementation
- **File**: `mpi_openmp/mpi_openmp_nBody.c`
- **Parallelization**: Two-level parallelization combining MPI and OpenMP
- **Features**:
  - MPI for inter-node communication
  - OpenMP for intra-node parallelization
  - Nested parallel regions with static scheduling
  - Optimal resource utilization

### 5. CUDA Implementation
- **File**: `CUDA c/cuda_simulation_modified.cu`
- **Parallelization**: GPU parallelization using CUDA
- **Features**:
  - Kernel functions for GPU computation
  - Memory management (host-device transfers)
  - Configurable block and grid dimensions
  - CUDA random number generation for particle initialization

## 🛠️ Prerequisites

### Required Software
- **C Compiler**: GCC 4.9+ or compatible
- **OpenMP**: libomp-dev (Linux) or built-in (macOS)
- **MPI**: OpenMPI 3.0+ or MPICH
- **CUDA**: CUDA Toolkit 10.0+ (for GPU implementation)
- **Python**: Python 3.6+ (for CUDA data generation)

### Installation Commands

#### Ubuntu/Debian
```bash
sudo apt-get update
sudo apt-get install gcc openmpi-bin libopenmpi-dev libomp-dev
sudo apt-get install nvidia-cuda-toolkit  # For CUDA support
```

#### macOS
```bash
brew install gcc openmpi
# CUDA requires manual installation from NVIDIA
```

#### CentOS/RHEL
```bash
sudo yum install gcc openmpi openmpi-devel
sudo yum install cuda-toolkit  # For CUDA support
```

## 🚀 Quick Start

### 1. Clone the Repository
```bash
git clone https://github.com/Orange812/Nbody-OpenMP-MPI-CUDA-.git
cd Nbody-OpenMP-MPI-CUDA-
```

### 2. Generate Test Data
```bash
cd "CUDA c"
python3 Run.py  # Generates particle data
```

### 3. Run Implementations

#### Sequential
```bash
cd sequential
chmod +x runme_sequential.sh
./runme_sequential.sh
```

#### OpenMP
```bash
cd opneMP
chmod +x runme_openMP.sh
./runme_openMP.sh
```

#### MPI
```bash
cd mpi
chmod +x runme_mpi.sh
./runme_mpi.sh
```

#### Hybrid MPI+OpenMP
```bash
cd mpi_openmp
chmod +x runme_mpi.sh
./runme_mpi.sh
```

#### CUDA
```bash
cd "CUDA c"
nvcc -o cuda_simulation cuda_simulation_modified.cu
./cuda_simulation 1000
```

## 📊 Performance Analysis

### Benchmarking Results

The project includes comprehensive performance testing across different configurations:

- **Particle Counts**: 1,000 to 10,000 particles
- **Thread Counts**: 2, 4, 8, 16 threads (OpenMP)
- **Process Counts**: 1, 2, 3, 4 processes (MPI)
- **GPU Configurations**: Various block sizes and thread counts

### Expected Performance Characteristics

1. **Sequential**: Baseline performance, O(N²) complexity
2. **OpenMP**: Linear speedup with thread count (up to physical cores)
3. **MPI**: Good scalability for large particle counts
4. **Hybrid**: Optimal performance combining both paradigms
5. **CUDA**: Significant speedup for large N, limited by memory bandwidth

## 🔬 Technical Implementation

### Algorithm Details

The N-body simulation uses the following approach:

1. **Force Calculation**: For each particle i, calculate gravitational force from all other particles j:
   ```
   F = G * m_i * m_j * (r_j - r_i) / |r_j - r_i|³
   ```

2. **Integration**: Update velocity and position using Euler's method:
   ```
   v_new = v_old + F * dt / m
   r_new = r_old + v_new * dt
   ```

3. **Softening**: Add small constant to prevent division by zero:
   ```
   r² = |r_j - r_i|² + ε
   ```

### Memory Management

- **Particle Structure**: 7 floats per particle (mass, x, y, z, vx, vy, vz)
- **Memory Layout**: Contiguous arrays for cache efficiency
- **CUDA Memory**: Explicit host-device memory management

### Parallelization Strategies

1. **OpenMP**: Loop-level parallelization with static scheduling
2. **MPI**: Domain decomposition with collective communication
3. **Hybrid**: Nested parallelization with load balancing
4. **CUDA**: Thread-level parallelization with shared memory optimization

## 📈 Results and Validation

### Output Files
- `sequential_output.txt`: Sequential results for validation
- `openmp_output.txt`: OpenMP results
- `parallel_output.txt`: MPI results
- `mpi_openmp_results.txt`: Hybrid results
- `particle_simulation_output.txt`: CUDA results

### Validation Process
1. Compare final particle positions across implementations
2. Verify conservation of energy and momentum
3. Check numerical stability and convergence

## 🎯 Use Cases

This project is ideal for:

- **Educational Purposes**: Learning parallel computing concepts
- **Research**: Benchmarking parallel algorithms
- **Performance Analysis**: Comparing different parallelization approaches
- **Scientific Computing**: Understanding N-body simulations
- **HPC Development**: Developing scalable scientific applications

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request. For major changes, please open an issue first to discuss what you would like to change.

### Development Guidelines
1. Follow existing code style and commenting conventions
2. Add appropriate error handling and validation
3. Include performance benchmarks for new features
4. Update documentation for any changes

## 📝 License

This project is open source and available under the [MIT License](LICENSE).

## 👨‍💻 Author

**Peixuan Ma**
- GitHub: [@Orange812](https://github.com/Orange812)
- Project: N-Body Parallel Computing Implementation

## 📚 References

1. Barnes, J., & Hut, P. (1986). A hierarchical O(N log N) force-calculation algorithm. Nature, 324(6096), 446-449.
2. Greengard, L. (1987). The rapid evaluation of potential fields in particle systems. MIT Press.
3. Plummer, H. C. (1911). On the problem of n bodies and of stellar evolution. Monthly Notices of the Royal Astronomical Society, 71(5), 460-470.

## 🔗 Related Projects

- [Barnes-Hut Algorithm](https://github.com/example/barnes-hut)
- [Fast Multipole Method](https://github.com/example/fmm)
- [CUDA N-Body Simulation](https://github.com/example/cuda-nbody)

---

**Note**: This project demonstrates various parallel computing techniques and is intended for educational and research purposes. For production use, consider implementing more sophisticated algorithms like Barnes-Hut or Fast Multipole Method for better scalability.
