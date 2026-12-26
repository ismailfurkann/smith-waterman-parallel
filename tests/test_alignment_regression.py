#!/usr/bin/env python3
"""Check all alignment executables against fixed and sequential results."""

import argparse
import math
import os
from pathlib import Path
import re
import shlex
import subprocess


ROOT = Path(__file__).resolve().parents[1]
MPI = shlex.split(os.environ.get("SW_MPI_LAUNCHER", "mpirun --bind-to none"))
ENV = dict(os.environ, OMP_NUM_THREADS="4", OMP_DYNAMIC="FALSE")
OUTPUT = re.compile(r"best=(\d+) i=(\d+) j=(\d+) checksum=(\d+) time=(\S+)\n")

PUBLIC = (
    (10, 10, 0, (4, 3, 5, 53)),
    (1000, 1000, 0, (22, 356, 813, 1026557)),
    (2000, 3000, 0, (24, 1994, 2135, 6187447)),
    (20000, 20000, 0, (32, 4969, 18131, 411094352)),
)

# Values from independent small full-matrix calculations.
SMALL = (
    (1, 1, 0, (0, 1, 1, 0)),
    (13, 19, 1, (6, 3, 15, 206)),  # A later maximum has a smaller column.
    (23, 1, 2, (2, 4, 1, 12)),
    (7, 4, 3, (6, 3, 3, 24)),
    (31, 33, 4, (7, 20, 14, 875)),
    (33, 31, 5, (15, 24, 18, 1335)),
    (63, 65, 6, (11, 59, 47, 3520)),
    (65, 63, 7, (24, 16, 13, 6488)),
    (64, 64, 1005699, (22, 31, 63, 8639)),
    (137, 113, 1005699, (24, 107, 108, 31858)),
    (3, 13, 4294967295, (6, 2, 9, 41)),
)

# A 64-bit reference sum for the first case is 5196738931, above 2**32.
LARGE = (
    (40000, 60000, 1005699, (66, 21437, 12373, 5196738931 % (2**32))),
    (100000, 100003, 1005699, (66, 21437, 12373, 215595909)),
)


def execute(command, timeout=240):
    return subprocess.run(command, cwd=ROOT, env=ENV, capture_output=True,
                          text=True, timeout=timeout)


def result(command):
    process = execute(command)
    match = OUTPUT.fullmatch(process.stdout)
    if process.returncode or not match:
        raise RuntimeError(f"{shlex.join(command)}\n{process.stderr}{process.stdout}")
    elapsed = float(match[5])
    if not math.isfinite(elapsed) or elapsed < 0:
        raise ValueError(f"{shlex.join(command)} has invalid time: {elapsed}")
    return tuple(map(int, match.groups()[:4]))


def verify_case(case):
    n, m, identifier, expected = case
    args = list(map(str, (n, m, identifier)))
    reference = result(["./sequential", *args])
    if reference != expected:
        raise ValueError(f"Sequential {args}: expected {expected}, got {reference}")

    ranks = "8" if m < 8 else "4"
    block = "19" if n < 1000 else "256"
    tile = "3" if n < 1000 else "64"
    mpi = [*MPI, "-np", ranks]
    commands = [
        ["./openmp_diagonal", *args],
        ["./openmp_tiled", *args, tile],
        [*mpi, "./mpi_pipeline", *args, block],
        [*mpi, "./mpi_hybrid", *args, block, tile],
        ["./cuda_naive", *args],
        ["./cuda_tiled", *args, "32"],
        ["./cuda_tiled", *args, "64"],
        ["./cuda_optimized", *args, "32"],
        ["./cuda_optimized", *args, "64"],
    ]
    if (n, m) == (137, 113):
        # Full-height blocks and edge tiles, including one rank with all columns.
        commands.extend([*MPI, "-np", str(r), "./mpi_hybrid", *args, b, t]
                        for r, b, t in [(1, str(n), "16"), (4, str(n), "16"),
                                        (4, "18", "1"), (4, "1", "2147483647")])

    for command in commands:
        actual = result(command)
        if actual != reference:
            raise ValueError(f"{shlex.join(command)}: expected {reference}, got {actual}")
    print(f"PASS {n}x{m} ID={identifier} {reference} ({1 + len(commands)} runs)", flush=True)
    return 1 + len(commands)


def verify_invalid():
    mpi = [*MPI, "-np", "3"]
    programs = [
        (["./sequential"], []), (["./openmp_diagonal"], []),
        (["./openmp_tiled"], ["8"]), ([*mpi, "./mpi_pipeline"], ["8"]),
        ([*mpi, "./mpi_hybrid"], ["8", "4"]), (["./cuda_naive"], []),
        (["./cuda_tiled"], ["32"]), (["./cuda_optimized"], ["64"]),
    ]
    bad_inputs = [
        ("bad", "4", "0"), ("4x", "4", "0"), ("4", "4x", "0"), ("4", "4", "0x"),
        ("-1", "4", "0"), ("4", "-1", "0"), ("0", "4", "0"), ("4", "0", "0"),
        ("4", "4", "-1"), ("4", "4", "4294967296"), ("2147483648", "4", "0"),
        ("2147483646", "2", "0"), ("715827883", "715827883", "1"),
    ]
    commands = []
    for program, extra in programs:
        commands.append(program)
        commands.extend([*program, *bad, *extra] for bad in bad_inputs)
        for i in range(len(extra)):
            for bad in ("0", "-1", "4x", "2147483648"):
                commands.append([*program, "4", "4", "0", *extra[:i], bad, *extra[i + 1:]])

    for program in ("cuda_tiled", "cuda_optimized"):
        commands.append([f"./{program}", "4", "4", "0", "31"])

    for program, extra in (("mpi_pipeline", ["8"]), ("mpi_hybrid", ["8", "4"])):
        # Start one MPI application and give rank 1 a different first argument.
        rank_command = (
            'program=$1; shift; '
            'case "$OMPI_COMM_WORLD_RANK:$PMI_RANK:$PMIX_RANK" in '
            '1:*|*:1:*|*:*:1) shift; set -- 4x "$@";; esac; '
            'exec "./$program" "$@"'
        )
        commands.append([*MPI, "-np", "2", "bash", "-c", rank_command, "_",
                         program, "4", "4", "0", *extra])

    for command in commands:
        process = execute(command, timeout=20)
        diagnosed = "Usage:" in process.stderr or "N and M must" in process.stderr
        if process.returncode != 1 or process.stdout or not diagnosed:
            raise ValueError(f"Expected a clean rejection: {shlex.join(command)}\n"
                             f"exit={process.returncode}\n{process.stderr}{process.stdout}")
    print(f"PASS {len(commands)} invalid command lines", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--large", action="store_true",
                        help="also check checksum wraparound and evaluation-scale cases")
    args = parser.parse_args()
    cases = PUBLIC + SMALL + (LARGE if args.large else ())
    runs = sum(verify_case(case) for case in cases)
    verify_invalid()
    print(f"All {runs} valid alignment runs passed.")


if __name__ == "__main__":
    main()
