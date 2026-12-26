
#!/bin/bash

set -euo pipefail

cd "$(dirname "$0")/.."

make sequential mpi_pipeline

run_test() {
    local N=$1
    local M=$2
    local ID=$3
    local ranks=$4
    local block=$5

    expected=$(./sequential "$N" "$M" "$ID")

    result=$(mpirun -np "$ranks" \
        ./mpi_pipeline "$N" "$M" "$ID" "$block")

    if [[ "${expected% time=*}" == "${result% time=*}" ]]; then
        echo "PASS: ${N}x${M}, ID=$ID, Ranks=$ranks, Block=$block"
    else
        echo "FAIL: ${N}x${M}, ID=$ID, Ranks=$ranks, Block=$block"
        echo "Expected: $expected"
        echo "Actual: $result"
        exit 1
    fi
}

run_test 10 10 0 2 4
run_test 1000 1000 0 4 64
run_test 2000 3000 0 4 128
run_test 20000 20000 0 4 256

for ranks in 1 2 4 8
do
    run_test 1000 1000 1005699 "$ranks" 64
    run_test 1 1 0 "$ranks" 4
    run_test 1 17 1005699 "$ranks" 4
    run_test 17 1 1005699 "$ranks" 4
    run_test 37 53 1005699 "$ranks" 7
    run_test 13 19 1005699 "$ranks" 1
done

echo "All MPI pipeline tests passed."
