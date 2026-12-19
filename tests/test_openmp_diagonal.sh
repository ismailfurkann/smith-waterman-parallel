
#!/bin/bash

set -euo pipefail

cd "$(dirname "$0")/.."

make sequential openmp_diagonal

run_test() {
    local N=$1
    local M=$2
    local ID=$3
    local threads=$4

    expected=$(./sequential "$N" "$M" "$ID")

    result=$(OMP_DYNAMIC=FALSE OMP_NUM_THREADS=$threads \
        ./openmp_diagonal "$N" "$M" "$ID")

    if [[ "${expected% time=*}" == "${result% time=*}" ]]; then
        echo "PASS: ${N}x${M}, ID=$ID, Threads=$threads"
    else
        echo "FAIL: ${N}x${M}, ID=$ID, Threads=$threads"
        echo "Expected: $expected"
        echo "Actual: $result"
        exit 1
    fi
}

run_test 10 10 0 4
run_test 1000 1000 0 4
run_test 2000 3000 0 4
run_test 20000 20000 0 4

for threads in 1 2 4 8 16
do
    run_test 1000 1000 1005699 "$threads"
    run_test 1 1 0 "$threads"
    run_test 1 17 1005699 "$threads"
    run_test 17 1 1005699 "$threads"
    run_test 37 53 1005699 "$threads"
done

echo "All OpenMP diagonal tests passed."
