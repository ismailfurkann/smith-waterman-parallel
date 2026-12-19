
#!/bin/bash

set -euo pipefail

cd "$(dirname "$0")/.."

make sequential openmp_diagonal
mkdir -p logs

N=${1:-20000}
M=${2:-20000}
ID=${3:-1005699}

LOG="logs/openmp_diagonal_${N}_${M}_${ID}.log"

reference=""

run_group() {
    local program=$1
    local threads=$2
    local -a times=()

    echo "Program: $program, Threads: $threads"

    for run in {1..5}
    do
        echo "Run $run"

        result=$(OMP_DYNAMIC=FALSE OMP_NUM_THREADS=$threads \
            /usr/bin/time -f "Peak memory: %M KiB" \
            "./$program" "$N" "$M" "$ID")

        echo "$result"

        if [[ -z "$reference" ]]; then
            reference="${result% time=*}"
        fi

        if [[ "${result% time=*}" != "$reference" ]]; then
            echo "ERROR: Incorrect result"
            exit 1
        fi

        times+=("${result##*time=}")
    done

    median=$(printf '%s\n' "${times[@]}" | sort -g | sed -n '3p')

    echo "Median time: $median seconds"
}

{
    echo "N=$N M=$M ID=$ID"

    run_group sequential 1
    baseline=$median

    for threads in 1 2 4 8 16
    do
        run_group openmp_diagonal "$threads"

        awk -v p="$threads" -v n="$N" -v m="$M" \
            -v t="$median" -v b="$baseline" \
            'BEGIN {
                printf "SUMMARY: Threads=%d Median=%.6f Speedup=%.4f Efficiency=%.2f%% GCUPS=%.6f\n",
                p, t, b/t, (b/t)/p*100, n*m/(t*1000000000)
            }'
    done

} 2>&1 | tee "$LOG"
