#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
output=${1:-"$root/results/phase4-$(date +%Y%m%d-%H%M%S)"}
id=${SW_ID:-1005699}
repetitions=${SW_REPETITIONS:-5}
python=${PYTHON:-python3}
python=$(command -v "$python")
[[ $python == /* ]] || python="$PWD/$python"
export PYTHON="$python"
mkdir -p "$(dirname "$output")"
mkdir "$output"
output=$(cd "$output" && pwd)
build=$(mktemp -d "${TMPDIR:-/tmp}/sw-phase4.XXXXXX")
trap 'rm -rf -- "$build"' EXIT

cp -r "$root/Makefile" "$root/src" "$root/tests" "$root/benchmarks" "$build/"
cd "$build"
export LC_ALL=C
{
    printf 'ID=%s repetitions=%s\n' "$id" "$repetitions"
    printf 'MPI launcher: %s\n' "${SW_MPI_LAUNCHER:-mpirun --bind-to none}"
    printf 'CUDA flags override: %s\n' "${SW_NVCCFLAGS:-Makefile default}"
    date -Iseconds
    uname -a
    lscpu
    free -h
    "${CXX:-g++}" --version
    "${MPICXX:-mpic++}" --showme:version || true
    "${NVCC:-nvcc}" --version
    nvidia-smi
    find src benchmarks tests -type f -print0 | sort -z | xargs -0 sha256sum
    sha256sum Makefile "$root/run_all.sh"
} > "$output/environment.log" 2>&1

flags=()
[[ -z ${CXX:-} ]] || flags+=("CXX=$CXX")
[[ -z ${MPICXX:-} ]] || flags+=("MPICXX=$MPICXX")
[[ -z ${NVCC:-} ]] || flags+=("NVCC=$NVCC")
[[ -z ${SW_NVCCFLAGS:-} ]] || flags+=("NVCCFLAGS=$SW_NVCCFLAGS")
make -j "${SW_BUILD_JOBS:-4}" all cuda "${flags[@]}" 2>&1 | tee "$output/build.log"
sha256sum sequential openmp_* mpi_* cuda_* >> "$output/environment.log"
if [[ ${SW_PROFILE_ONLY:-0} == 1 ]]; then
    bash benchmarks/profile_phase4.sh "$output/profiles" "$id" 2>&1 | tee "$output/profiling.log"
    exit
fi
"$python" -B tests/test_alignment_regression.py --large </dev/null 2>&1 | tee "$output/correctness.log"
if [[ ${SW_VERIFY_ONLY:-0} == 1 ]]; then
    exit
fi
bash benchmarks/benchmark_tile_sizes.sh 20000 20000 "$id" 8 </dev/null 2>&1 \
    | tee "$output/openmp_tile_sweep.log"
"$python" -B benchmarks/run_phase4.py "$output" --id "$id" --repetitions "$repetitions" \
    </dev/null 2>&1 | tee "$output/benchmark.log"
"$python" -B benchmarks/analyze_phase4.py "$output"

bash benchmarks/profile_phase4.sh "$output/profiles" "$id" 2>&1 | tee "$output/profiling.log"
if [[ ${SW_REPEAT_MPI:-0} == 1 ]]; then
    "$python" -B benchmarks/run_mpi_phase3.py --output "$output/mpi_phase3" \
        --id "$id" --repetitions "$repetitions"
    "$python" -B benchmarks/analyze_mpi_phase3.py "$output/mpi_phase3"
fi
printf 'Artifacts saved to %s\n' "$output"
