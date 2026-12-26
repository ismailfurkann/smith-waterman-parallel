#!/usr/bin/env bash
set -euo pipefail

out=$1
id=$2
n=20000
m=20000
mkdir -p "$out"
nsys=${NSYS:-nsys}
ncu=${NCU:-ncu}
systems=false
compute=false
metrics=()
{
    if command -v "$nsys"; then
        systems=true
        "$nsys" --version
        "$nsys" status --environment || true
        devices=$("$nsys" profile --gpu-metrics-devices=help 2>&1) || true
        printf '%s\n' "$devices"
        if grep -Eq '^[[:space:]]*0:' <<< "$devices"; then
            metrics=(--gpu-metrics-devices=0)
        fi
    else
        printf 'Nsight Systems CLI missing: %s\n' "$nsys"
    fi
    if command -v "$ncu"; then
        compute=true
        "$ncu" --version
    else
        printf 'Nsight Compute CLI missing: %s\n' "$ncu"
    fi
} > "$out/tools.log" 2>&1

run_logged() {
    local log=$1
    shift
    printf '%q ' "$@" >> "$log"
    printf '\n' >> "$log"
    local status=0
    "$@" >> "$log" 2>&1 || status=$?
    printf '\nexit=%d\n' "$status" >> "$log"
    return "$status"
}

for config in cuda_naive cuda_tiled:32 cuda_tiled:64 cuda_optimized:32 cuda_optimized:64; do
    program=${config%%:*}
    name=${config/:/_}
    args=("$n" "$m" "$id")
    if [[ $config == *:* ]]; then
        tile=${config#*:}
        args+=("$tile")
        skip=$(((n + tile - 1) / tile - 1))
        kernel=tile_wave
    else
        skip=$((n - 1))
        kernel=cell_wave
    fi
    if $systems; then
        if ! run_logged "$out/$name.systems.log" "$nsys" profile --trace=cuda \
                --sample=none --cpuctxsw=none --cuda-memory-usage=true "${metrics[@]}" \
                --output="$out/$name" "./$program" "${args[@]}" && ((${#metrics[@]})); then
            run_logged "$out/$name.systems.log" "$nsys" profile --trace=cuda \
                --sample=none --cpuctxsw=none --cuda-memory-usage=true --force-overwrite=true \
                --output="$out/$name" "./$program" "${args[@]}" || true
        fi
        if [[ -s $out/$name.nsys-rep ]]; then
            run_logged "$out/$name.systems.log" "$nsys" stats \
                --report cuda_api_sum,cuda_gpu_kern_sum,cuda_kern_exec_sum --format csv \
                --output "$out/$name" "$out/$name.nsys-rep" || true
        fi
    fi
    if $compute; then
        run_logged "$out/$name.compute.log" "$ncu" --set basic \
            --section MemoryWorkloadAnalysis --kernel-name "regex:$kernel" \
            --launch-skip "$skip" --launch-count 1 --export "$out/$name" \
            "./$program" "${args[@]}" || true
        if [[ -s $out/$name.ncu-rep ]]; then
            run_logged "$out/$name.compute.log" "$ncu" --import "$out/$name.ncu-rep" \
                --page raw --csv || true
        fi
    fi
    if command -v nvidia-smi >/dev/null; then
        # Device-wide NVML samples from a separate evaluation-scale run.
        nvidia-smi --query-gpu=timestamp,index,utilization.gpu --format=csv,noheader,nounits \
            --loop-ms=100 > "$out/$name.nvml.csv" 2> "$out/$name.nvml.stderr" &
        sampler=$!
        sleep 0.3
        large_args=(100000 100000 "$id" "${args[@]:3}")
        date '+%Y/%m/%d %H:%M:%S.%3N' > "$out/$name.nvml.window"
        run_logged "$out/$name.nvml.log" "./$program" "${large_args[@]}" || true
        date '+%Y/%m/%d %H:%M:%S.%3N' >> "$out/$name.nvml.window"
        kill "$sampler" 2>/dev/null || true
        wait "$sampler" 2>/dev/null || true
        if [[ ! -s $out/$name.nvml.stderr ]]; then
            rm -f -- "$out/$name.nvml.stderr"
        fi
    fi
done

"${PYTHON:-python3}" -B benchmarks/summarize_nsys.py "$out"
