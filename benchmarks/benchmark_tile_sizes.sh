
#!/bin/bash

set -euo pipefail

cd "$(dirname "$0")/.."

make sequential openmp_tiled
mkdir -p logs

N=${1:-20000}
M=${2:-20000}
ID=${3:-1005699}
THREADS=${4:-8}

LOG="logs/tile_sizes_${N}_${M}_${ID}_${THREADS}.log"

{
    echo "N=$N M=$M ID=$ID Threads=$THREADS"

    reference=$(./sequential "$N" "$M" "$ID")
    echo "Reference: $reference"
    reference="${reference% time=*}"

    for tile in 8 16 32 64 128 256
    do
        echo "Tile size: $tile"

        times=()

        for run in {1..5}
        do
            echo "Run $run"

            result=$(OMP_DYNAMIC=FALSE OMP_NUM_THREADS=$THREADS \
                /usr/bin/time -f "Peak memory: %M KiB" \
                ./openmp_tiled "$N" "$M" "$ID" "$tile")

            echo "$result"

            if [[ "${result% time=*}" != "$reference" ]]; then
                echo "ERROR: Incorrect result"
                exit 1
            fi

            times+=("${result##*time=}")
        done

        median=$(printf '%s\n' "${times[@]}" | sort -g | sed -n '3p')

        awk -v tile="$tile" -v n="$N" -v m="$M" \
            -v t="$median" \
            'BEGIN {
                printf "TILE_SUMMARY: Tile=%d Median=%.6f GCUPS=%.6f\n",
                tile, t, n*m/(t*1000000000)
            }'
    done

} 2>&1 | tee "$LOG"
