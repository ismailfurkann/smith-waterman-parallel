CXX = g++
MPICXX = mpic++
NVCC = nvcc
CXXFLAGS = -O3 -std=c++17 -fopenmp
MPIFLAGS = -O3 -std=c++17 -DOMPI_SKIP_MPICXX
NVCCFLAGS = -O3 -std=c++17

WORKLOAD = src/common/workload.hpp src/common/arguments.hpp
CUDA_HEADERS = $(WORKLOAD) src/cuda/common.cuh

all: sequential openmp_diagonal openmp_tiled mpi_pingpong mpi_pipeline mpi_hybrid

sequential: src/sequential/main.cpp $(WORKLOAD)
	$(CXX) $(CXXFLAGS) $< -o $@

openmp_diagonal: src/openmp/diagonal.cpp $(WORKLOAD)
	$(CXX) $(CXXFLAGS) $< -o $@

openmp_tiled: src/openmp/tiled.cpp $(WORKLOAD)
	$(CXX) $(CXXFLAGS) $< -o $@

mpi_pingpong: src/mpi/pingpong.cpp
	$(MPICXX) $(MPIFLAGS) $< -o $@

mpi_pipeline: src/mpi/pipeline.cpp $(WORKLOAD)
	$(MPICXX) $(MPIFLAGS) $< -o $@

mpi_hybrid: src/mpi/pipeline.cpp src/mpi/hybrid_block.hpp $(WORKLOAD)
	$(MPICXX) $(MPIFLAGS) -fopenmp -DSW_HYBRID $< -o $@

cuda: cuda_naive cuda_tiled cuda_optimized

cuda_naive: src/cuda/naive.cu $(CUDA_HEADERS)
	$(NVCC) $(NVCCFLAGS) $< -o $@

cuda_tiled: src/cuda/tiled.cu $(CUDA_HEADERS)
	$(NVCC) $(NVCCFLAGS) $< -o $@

cuda_optimized: src/cuda/tiled.cu $(CUDA_HEADERS)
	$(NVCC) $(NVCCFLAGS) -DSW_CUDA_CACHE_SEQUENCES $< -o $@

clean:
	rm -f sequential openmp_diagonal openmp_tiled mpi_pingpong mpi_pipeline mpi_hybrid cuda_naive cuda_tiled cuda_optimized

.PHONY: all cuda clean
