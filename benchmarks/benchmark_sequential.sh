
#!/bin/bash

set -euo pipefail

cd "$(dirname "$0")/.."

make sequential
mkdir -p logs

N=${1:-20000}
M=${2:-20000}
ID=${3:-1005699}

LOG="logs/sequential_${N}_${M}_${ID}.log"

{
    echo "N=$N M=$M ID=$ID"
    echo "CPU information:"
    lscpu

    echo "Memory information:"
    free -h

    echo "Compiler information:"
    g++ --version

    for run in {1..5}
    do
        echo "Run $run"
        /usr/bin/time -v ./sequential "$N" "$M" "$ID"
    done
} 2>&1 | tee "$LOG"

median=$(awk '/^best=/ {
    split($NF, a, "=")
    print a[2]
}' "$LOG" | sort -g | sed -n '3p')

echo "Median time: $median seconds" | tee -a "$LOG"

awk -v n="$N" -v m="$M" -v t="$median" \
'BEGIN {
    printf "GCUPS: %.6f\n", n*m/(t*1000000000)
}' | tee -a "$LOG"
