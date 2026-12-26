#!/usr/bin/env bash
# Run from any directory after building the CPU and CUDA targets.
set -euo pipefail
cd "$(dirname "$0")/.."

run() {
    printf '$'
    printf ' %q' "$@"
    printf '\n'
    "$@"
}

run ./sequential 137 113 5
run env OMP_NUM_THREADS=4 ./openmp_diagonal 137 113 5
run env OMP_NUM_THREADS=4 ./openmp_tiled 137 113 5 16
run mpirun --bind-to none -np 4 ./mpi_pipeline 137 113 5 48
run env OMP_NUM_THREADS=2 mpirun --bind-to none -np 4 ./mpi_hybrid 137 113 5 48 16
run ./cuda_tiled 137 113 5 32
run ./cuda_tiled 137 113 5 64
