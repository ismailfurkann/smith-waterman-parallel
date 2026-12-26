
#!/bin/bash

set -euo pipefail

cd "$(dirname "$0")/.."

make sequential

run_test() {
    N=$1
    M=$2
    expected=$3

    result=$(./sequential "$N" "$M" 0)

    echo "$result"

    if [[ "$result" == "$expected time="* ]]; then
        echo "PASS: ${N}x${M}"
    else
        echo "FAIL: ${N}x${M}"
        exit 1
    fi
}

run_test 10 10 "best=4 i=3 j=5 checksum=53"
run_test 1000 1000 "best=22 i=356 j=813 checksum=1026557"
run_test 2000 3000 "best=24 i=1994 j=2135 checksum=6187447"
run_test 20000 20000 "best=32 i=4969 j=18131 checksum=411094352"

echo "All sequential tests passed."
