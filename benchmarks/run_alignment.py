#!/usr/bin/env python3
"""Cross-check the alignment programs and benchmark validated configurations."""

import argparse
import csv
from dataclasses import asdict, dataclass
import os
from pathlib import Path
import re
import shlex
from statistics import mean, stdev
import subprocess
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = re.compile(r"best=(\d+) i=(\d+) j=(\d+) checksum=(\d+) time=([\deE.+-]+)")
MPI = shlex.split(os.environ.get("SW_MPI_LAUNCHER", "mpirun --bind-to none"))


@dataclass(frozen=True)
class Config:
    method: str
    ranks: int = 1
    threads: int = 1
    block: int = 0
    tile: int = 0

    def command(self, case):
        command = [f"./{self.method}", *map(str, case)]
        if self.block:
            command.append(str(self.block))
        if self.tile:
            command.append(str(self.tile))
        if self.method.startswith("mpi_"):
            command = [*MPI, "-np", str(self.ranks), *command]
        return command


SEQUENTIAL = Config("sequential")


def run(config, case):
    command = config.command(case)
    env = dict(os.environ, OMP_NUM_THREADS=str(config.threads),
               OMP_DYNAMIC="FALSE", OMP_PROC_BIND="FALSE")
    start = perf_counter()
    process = subprocess.run(command, cwd=ROOT, env=env, text=True,
                             capture_output=True, timeout=120)
    total = perf_counter() - start
    if process.returncode:
        raise RuntimeError(f"{shlex.join(command)}\n{process.stderr}{process.stdout}")
    result = OUTPUT.fullmatch(process.stdout.strip())
    if result is None:
        raise ValueError(f"Unrecognized output for {shlex.join(command)}: {process.stdout!r}")
    return tuple(map(int, result.groups()[:4])), float(result[5]), total


def check(config, case, expected):
    actual, compute, total = run(config, case)
    if actual != expected:
        raise ValueError(f"{config} / {case}: sequential {expected}, got {actual}")
    return compute, total


def verify(cpu_only):
    cases = [(1, 1, 0), (1, 19, 1), (23, 1, 2), (7, 4, 3), (2, 71, 4),
             (37, 53, 5), (67, 129, 6), (130, 63, 7), (1000, 1000, 0),
             (2000, 3000, 1005699), (20000, 20000, 0)]
    count = 0
    for n, m, identifier in cases:
        case = (n, m, identifier)
        expected, _, _ = run(SEQUENTIAL, case)
        ranks = 8 if min(n, m) <= 4 else 4
        block = 256 if n >= 1000 else 9
        tile = 32 if n >= 1000 else 3
        configs = [Config("openmp_diagonal", threads=4),
                   Config("openmp_tiled", threads=4, tile=tile),
                   Config("mpi_pipeline", ranks=ranks, block=block),
                   Config("mpi_hybrid", ranks=ranks, threads=3, block=block, tile=tile)]
        if not cpu_only:
            configs.extend(Config("cuda_tiled", tile=size) for size in (32, 64))
        if (n, m) == (37, 53):
            configs.extend(Config("mpi_hybrid", ranks=r, threads=t, block=b, tile=k)
                           for r, t, b, k in [(1, 1, 1, 1), (1, 4, 40, 7), (2, 4, 16, 1),
                                              (4, 2, 13, 25), (8, 2, 40, 8)])
        for config in configs:
            check(config, case, expected)
            count += 1
        best, i, j, checksum = expected
        print(f"PASS {n}x{m}, ID={identifier}: best={best} i={i} j={j} "
              f"checksum={checksum} ({len(configs)} comparisons)", flush=True)
    print(f"All {count} comparisons passed.")


def configurations(cpu_only):
    configs = [SEQUENTIAL]
    for threads in (1, 2, 4, 8, 16):
        configs.append(Config("openmp_diagonal", threads=threads))
        configs.append(Config("openmp_tiled", threads=threads, tile=256))
    configs.extend(Config("mpi_pipeline", ranks=r, block=256) for r in (1, 2, 4, 8))
    configs.extend(Config("mpi_hybrid", ranks=r, threads=t, block=256, tile=64)
                   for r, t in [(1, 2), (2, 2), (2, 4), (4, 2), (4, 4), (8, 2)])
    if not cpu_only:
        configs.extend(Config("cuda_tiled", tile=t) for t in (32, 64))
    return configs


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def benchmark(case, repetitions, output, cpu_only):
    configs = configurations(cpu_only)
    expected, _, _ = run(SEQUENTIAL, case)
    n, m, identifier = case
    best, i, j, checksum = expected
    rows = []
    timings = {config: [] for config in configs}
    for trial in range(1, repetitions + 1):
        # Interleave configurations and rotate their order between trials.
        offset = (trial - 1) * 5 % len(configs)
        for config in configs[offset:] + configs[:offset]:
            compute, total = check(config, case, expected)
            timings[config].append((compute, total))
            rows.append(dict(asdict(config), n=n, m=m, id=identifier, trial=trial,
                             compute_s=compute, total_s=total, best=best, i=i, j=j,
                             checksum=checksum))
        print(f"Completed trial {trial}/{repetitions} ({len(configs)} validated runs)", flush=True)

    base_compute, base_total = map(mean, zip(*timings[SEQUENTIAL]))
    summary = []
    for config, samples in timings.items():
        compute, total = zip(*samples)
        compute_mean, total_mean = mean(compute), mean(total)
        speedup = base_compute / compute_mean
        total_speedup = base_total / total_mean
        workers = config.ranks * config.threads if config.method != "cuda_tiled" else None
        summary.append(dict(asdict(config), n=n, m=m, id=identifier, trials=len(samples),
                            cpu_workers=workers, mean_compute_s=compute_mean,
                            compute_sd_s=stdev(compute), mean_total_s=total_mean,
                            total_sd_s=stdev(total), compute_speedup=speedup,
                            total_speedup=total_speedup,
                            compute_efficiency=speedup / workers if workers else None,
                            total_efficiency=total_speedup / workers if workers else None))

    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "alignment_trials.csv", rows)
    write_csv(output / "alignment_summary.csv", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("verify", "benchmark"))
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--size", type=int, nargs=2, default=(20000, 20000), metavar=("N", "M"))
    parser.add_argument("--id", type=int, default=1005699)
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    if args.mode == "verify":
        verify(args.cpu_only)
    else:
        if args.repetitions < 3 or min(args.size) < 1:
            parser.error("benchmark requires at least three repetitions and positive dimensions")
        benchmark((*args.size, args.id), args.repetitions, args.output, args.cpu_only)


if __name__ == "__main__":
    main()
