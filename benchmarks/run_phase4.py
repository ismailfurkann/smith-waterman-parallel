#!/usr/bin/env python3
"""Measure and verify the CUDA sweep and the common CPU/GPU workload."""

import argparse
import csv
from dataclasses import asdict
from math import isfinite
import os
from pathlib import Path
import random
import re
import shlex
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

from run_alignment import Config, OUTPUT, SEQUENTIAL


CUDA = [Config("cuda_naive")] + [
    Config(method, tile=tile)
    for method in ("cuda_tiled", "cuda_optimized") for tile in (32, 64)
]
OPENMP = [
    Config(method, threads=threads, tile=tile)
    for method, tile in (("openmp_diagonal", 0), ("openmp_tiled", 256))
    for threads in (1, 2, 4, 8, 16)
]
MPI_CONFIGS = [Config("mpi_pipeline", ranks=8, block=32),
               Config("mpi_hybrid", threads=8, block=256, tile=32)]
PUBLIC = {(10, 10): (4, 3, 5, 53), (1000, 1000): (22, 356, 813, 1026557),
          (2000, 3000): (24, 1994, 2135, 6187447),
          (20000, 20000): (32, 4969, 18131, 411094352)}


def device_bytes(config, n, m):
    """Requested live global buffers from DeviceBuffer counts and CUDA ABI sizes."""
    if config.method == "cuda_naive":
        return n + m + 12 * (n + 1) + 16 * ((min(n, m) + 255) // 256) + 16
    if config.method in ("cuda_tiled", "cuda_optimized"):
        rows = (n + config.tile - 1) // config.tile
        return n + m + 24 * rows * config.tile + 16 * rows + 16
    return None


def run(config, case, memory_log):
    program = config.command(case)
    time_command = ["/usr/bin/time", "-a", "-f", "phase4_rss_kib=%M", "-o", str(memory_log)]
    if config.method.startswith("mpi_"):
        index = program.index(f"./{config.method}")
        command = program[:index] + time_command + program[index:]
    else:
        command = time_command + program
    memory_log.write_text("")
    env = dict(os.environ, LC_ALL="C", OMP_NUM_THREADS=str(config.threads),
               OMP_DYNAMIC="FALSE", OMP_PLACES="cores", OMP_PROC_BIND="close")
    env.pop("OMP_WAIT_POLICY", None)
    start = perf_counter()
    process = subprocess.run(command, env=env, capture_output=True, text=True, timeout=600)
    wall = perf_counter() - start
    match = OUTPUT.fullmatch(process.stdout.strip())
    memory = [int(value) for value in re.findall(r"^phase4_rss_kib=(\d+)$",
                                                memory_log.read_text(), re.MULTILINE)]
    if process.returncode or match is None or len(memory) != config.ranks or min(memory) <= 0:
        raise RuntimeError(f"{shlex.join(command)}\n{process.stdout}{process.stderr}"
                           f"RSS log: {memory_log.read_text()}")
    compute = float(match[5])
    if not isfinite(compute) or compute <= 0:
        raise RuntimeError(f"Invalid compute timer: {match[0]}")
    return tuple(map(int, match.groups()[:4])), compute, wall, max(memory), shlex.join(program)


def benchmark(output, identifier, repetitions):
    if identifier == 0:
        cases = [("comparison", 20000, 20000, 0)] + [
            ("public", n, m, 0) for n, m in PUBLIC if (n, m) != (20000, 20000)
        ]
    else:
        cases = [("comparison", 20000, 20000, identifier)] + [
            ("public", n, m, 0) for n, m in PUBLIC
        ]
    cases.append(("evaluation", 100000, 100000, identifier))
    rng = random.Random(403)
    with TemporaryDirectory(prefix="sw-phase4-rss-") as directory, (
        output / "trials.csv"
    ).open("x", newline="", encoding="utf-8") as file:
        writer = None
        for workload, n, m, case_id in cases:
            case = (n, m, case_id)
            configs = CUDA + (OPENMP + MPI_CONFIGS if workload == "comparison" else [])
            expected = PUBLIC.get((n, m)) if case_id == 0 else None
            for trial in range(1, repetitions + 1):
                order = list(configs)
                rng.shuffle(order)
                for config in [SEQUENTIAL, *order]:
                    result, compute, wall, rss, command = run(
                        config, case, Path(directory) / "rss.log")
                    if expected is None:
                        expected = result
                    if result != expected:
                        raise ValueError(f"{command}: expected {expected}, got {result}")
                    best, i, j, checksum = result
                    row = dict(workload=workload, n=n, m=m, id=case_id, **asdict(config),
                               trial=trial, compute_s=compute, wall_s=wall, host_peak_rss_kib=rss,
                               gpu_requested_bytes=device_bytes(config, n, m), best=best,
                               i=i, j=j, checksum=checksum, command=command)
                    if writer is None:
                        writer = csv.DictWriter(file, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                    file.flush()
                print(f"{workload} {n}x{m} ID={case_id} trial {trial}/{repetitions}"
                      f" ({len(configs) + 1} verified)", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--id", type=int, default=1005699)
    parser.add_argument("--repetitions", type=int, default=5)
    args = parser.parse_args()
    if args.repetitions < 5 or not 0 <= args.id <= 2**32 - 1:
        parser.error("use at least five repetitions and a uint32 ID")
    benchmark(args.output, args.id, args.repetitions)
