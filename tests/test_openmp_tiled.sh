
#!/bin/bash

set -euo pipefail

cd "$(dirname "$0")/.."

make sequential openmp_tiled

run_test() {
    local N=$1
    local M=$2
    local ID=$3
    local threads=$4
    local tile=$5

    expected=$(./sequential "$N" "$M" "$ID")

    result=$(OMP_DYNAMIC=FALSE OMP_NUM_THREADS=$threads \
        ./openmp_tiled "$N" "$M" "$ID" "$tile")

    if [[ "${expected% time=*}" == "${result% time=*}" ]]; then
        echo "PASS: ${N}x${M}, ID=$ID, Threads=$threads, Tile=$tile"
    else
        echo "FAIL: ${N}x${M}, ID=$ID, Threads=$threads, Tile=$tile"
        echo "Expected: $expected"
        echo "Actual: $result"
        exit 1
    fi
}

run_test 10 10 0 4 4
run_test 1000 1000 0 4 32
run_test 2000 3000 0 4 64
run_test 20000 20000 0 4 64

for threads in 1 2 4 8 16
do
    run_test 1000 1000 1005699 "$threads" 32
    run_test 1 1 0 "$threads" 64
    run_test 1 17 1005699 "$threads" 4
    run_test 17 1 1005699 "$threads" 4
    run_test 37 53 1005699 "$threads" 7
    run_test 13 19 1005699 "$threads" 1
done

echo "All OpenMP tiled tests passed."
