#!/usr/bin/env python3
"""Run pinned MPI experiments and retain each raw observation."""

import argparse
from collections import defaultdict
import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shlex
import shutil
from statistics import mean, median
import struct
import subprocess
import tempfile
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
SIZE = (32000, 32000)
RANKS = (1, 2, 4, 8)
HEIGHTS = (16, 32, 64, 128, 256, 512, 1024, 2048, 4096)
SCALING_BLOCK = 256
HYBRID_TILE = 32
INT_BYTES = struct.calcsize("@i")
OUTPUT = re.compile(r"best=(\d+) i=(\d+) j=(\d+) checksum=(\d+) time=(\S+)")
RANK_MASK = re.compile(r"^rank_affinity rank=(\d+) host=(\S+) cpus=([\d,-]+)$", re.M)
THREAD_MASK = re.compile(r"^openmp rank=0 thread=\d+ cpu=(\d+)$", re.M)
PIN_RANK = r'''
set -euo pipefail
IFS=, read -ra cpus <<< "$SW_PHASE3_CPUS"
rank=$OMPI_COMM_WORLD_RANK
first=$((rank * OMP_NUM_THREADS))
allowed=("${cpus[@]:first:OMP_NUM_THREADS}")
mask=$(IFS=,; echo "${allowed[*]}")
export OMP_AFFINITY_FORMAT="openmp rank=$rank thread=%n cpu=%A"
exec taskset -c "$mask" bash -c '
  current=$(taskset -pc $$)
  printf "rank_affinity rank=%s host=%s cpus=%s\n" "$OMPI_COMM_WORLD_RANK" "$HOSTNAME" "${current##*: }" >&2
  exec "$@"
' rank "$@"
'''


@dataclass(frozen=True)
class Config:
    experiment: str
    method: str
    n: int
    m: int
    ranks: int = 1
    threads: int = 1
    block: int = 0
    tile: int = 0


def capture(log, label, command, cwd, updates=None, required=True):
    start = perf_counter()
    process = subprocess.run(command, cwd=cwd, env={**os.environ, **(updates or {})},
                             capture_output=True, text=True, timeout=180)
    wall = perf_counter() - start
    entry = dict(label=label, utc=datetime.now(timezone.utc).isoformat(), argv=command,
                 cwd=str(cwd), environment=updates or {}, exit_code=process.returncode,
                 wall_s=wall, stdout=process.stdout, stderr=process.stderr)
    with log.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(entry) + "\n")
    if process.returncode and required:
        raise RuntimeError(f"{shlex.join(command)}\n{process.stderr}{process.stdout}")
    return process, wall


def physical_cpus(topology):
    allowed = os.sched_getaffinity(0)
    sockets = defaultdict(dict)
    for line in topology.splitlines():
        if line.startswith("#") or not line:
            continue
        cpu, core, socket, online = line.split(",")
        if online == "Y" and int(cpu) in allowed:
            sockets[int(socket)].setdefault(int(core), int(cpu))
    cores = max(sockets.values(), key=len)
    if len(cores) < max(RANKS):
        raise RuntimeError("These experiments need eight accessible cores on one socket.")
    return list(cores.values())[:max(RANKS)]


def expanded_mask(mask):
    cpus = set()
    for component in mask.split(","):
        first, _, last = component.partition("-")
        cpus.update(range(int(first), int(last or first) + 1))
    return cpus


def check_placement(stderr, cpus, ranks, threads, probe=False):
    bindings = RANK_MASK.findall(stderr)
    expected = {r: set(cpus[r * threads:(r + 1) * threads]) for r in range(ranks)}
    actual = {int(r): expanded_mask(m) for r, _, m in bindings}
    if len(bindings) != ranks or actual != expected or len({h for _, h, _ in bindings}) != 1:
        raise ValueError(f"Unexpected rank placement:\n{stderr}")
    # libgomp reports workers only for a non-serialized parallel region.
    if probe and threads > 1 and set(map(int, THREAD_MASK.findall(stderr))) != expected[0]:
        raise ValueError(f"Unexpected OpenMP thread placement:\n{stderr}")


def mpi_command(ranks, executable, args):
    return ["mpirun", "--bind-to", "none", "--map-by", "slot", "-np", str(ranks),
            "bash", "-c", PIN_RANK, "pin-rank", f"./{executable}", *args]


def environment(cpus, threads, probe=False):
    return dict(SW_PHASE3_CPUS=",".join(map(str, cpus)), OMP_NUM_THREADS=str(threads),
                OMP_DYNAMIC="FALSE", OMP_PROC_BIND="close", OMP_PLACES="threads",
                OMP_DISPLAY_AFFINITY="TRUE" if probe else "FALSE")


def alignment(log, build, cpus, config, identifier, trial, probe=False):
    args = list(map(str, (config.n, config.m, identifier)))
    if config.block:
        args.append(str(config.block))
    if config.tile:
        args.append(str(config.tile))
    if config.method == "sequential":
        command = ["taskset", "-c", str(cpus[0]), "./sequential", *args]
    else:
        command = mpi_command(config.ranks, config.method, args)
    label = f"{config.experiment}/{config.method}/{config.ranks}x{config.threads}/B{config.block}/{trial}"
    process, wall = capture(log, label, command, build, environment(cpus, config.threads, probe))
    if config.method != "sequential":
        check_placement(process.stderr, cpus, config.ranks, config.threads, probe)
    match = OUTPUT.fullmatch(process.stdout.strip())
    if not match:
        raise ValueError(f"Unexpected output: {process.stdout!r}")
    elapsed = float(match[5])
    if not math.isfinite(elapsed) or elapsed <= 0:
        raise ValueError(f"Invalid reported time: {elapsed}")
    best, i, j, checksum = map(int, match.groups()[:4])
    row = dict(asdict(config), id=identifier, trial=trial, compute_s=elapsed, wall_s=wall,
               best=best, i=i, j=j, checksum=checksum)
    return (best, i, j, checksum), row


def affine_fit(points):
    x = mean(size for size, _ in points)
    y = mean(seconds for _, seconds in points)
    beta = sum((size - x) * (seconds - y) for size, seconds in points) / sum(
        (size - x) ** 2 for size, _ in points)
    return y - beta * x, beta


def ping_medians(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[int(row["bytes"])].append((int(row["trial"]), float(row["one_way_seconds"])))
    if set(groups) != {2 ** k for k in range(25)} or any(
            sorted(t for t, _ in values) != list(range(1, 6)) or
            any(not math.isfinite(s) or s <= 0 for _, s in values) for values in groups.values()):
        raise ValueError("Expected five positive timings per ping-pong message size.")
    return sorted((size, median(s for _, s in values)) for size, values in groups.items())


def model_time(n, m, ranks, block, tc, alpha, beta):
    """Charge outbound transfers to both arrival and sender availability."""
    widths = [m // ranks + (r < m % ranks) for r in range(ranks)]
    finished = [0.0] * ranks
    previous_link = 0.0
    for first in range(0, n, block):
        height = min(block, n - first)
        link = alpha + beta * INT_BYTES * (height + 1)
        for rank, width in enumerate(widths):
            ready = finished[rank] + (previous_link if rank < ranks - 1 else 0.0)
            arrival = finished[rank - 1] + link if rank else 0.0
            finished[rank] = max(ready, arrival) + tc * height * width
        previous_link = link
    return finished[-1]


def planned_runs(tc, points):
    n, m = SIZE
    ranks = max(RANKS)
    # Bracket experiment messages with measured powers of two.
    fit_min = 1 << ((INT_BYTES * (min(HEIGHTS) + 1)).bit_length() - 1)
    fit_max = 1 << (INT_BYTES * (max(HEIGHTS) + 1) - 1).bit_length()
    alpha, beta = affine_fit([(size, t) for size, t in points if fit_min <= size <= fit_max])
    if alpha <= 0 or beta <= 0:
        raise ValueError(f"Nonphysical pipeline-range fit: alpha={alpha}, beta={beta}")
    per_row = tc * m / ranks
    q = INT_BYTES * beta
    smooth = math.sqrt(n * (alpha + q) / ((ranks - 1) * per_row + (ranks - 2) * q))
    lo, hi = min(HEIGHTS), max(HEIGHTS)

    def predict(block):
        return model_time(n, m, ranks, block, tc, alpha, beta)

    exact = min(range(lo, hi + 1), key=predict)
    heights = sorted(set(HEIGHTS) | {min(hi, max(lo, round(smooth))), exact})
    model = dict(n=n, m=m, ranks=ranks, tc_s_per_cell=tc, alpha_s=alpha,
                 beta_s_per_byte=beta, int_bytes=INT_BYTES, fit_min_bytes=fit_min,
                 fit_max_bytes=fit_max, smooth_optimum_rows=smooth, integer_optimum_rows=exact,
                 optimum_predicted_s=predict(exact), tested_heights=heights)
    configs = [Config("block_height", "mpi_pipeline", n, m, ranks, block=b) for b in heights]
    for r in RANKS:
        configs.extend([
            Config("strong", "mpi_pipeline", n, m, r, block=SCALING_BLOCK),
            Config("weak", "mpi_pipeline", 16000, 4000 * r, r, block=SCALING_BLOCK),
            Config("hybrid", "mpi_pipeline", n, m, r, block=SCALING_BLOCK),
            Config("hybrid", "mpi_hybrid", n, m, 1, r, SCALING_BLOCK, HYBRID_TILE),
        ])
    return configs, model


def run(build, output, identifier, repetitions):
    log = output / "commands.jsonl"
    shutil.copytree(ROOT / "src", build / "src")
    shutil.copy2(ROOT / "Makefile", build)
    files = [build / "Makefile", *sorted((build / "src").rglob("*"))]
    hashes = {str(p.relative_to(build)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in files if p.is_file()}
    environment_probes = {
        "kernel": ["uname", "-a"], "memory": ["free", "-h"], "cpu": ["lscpu"],
        "topology": ["lscpu", "-p=CPU,CORE,SOCKET,ONLINE"], "compiler": ["g++", "--version"],
        "mpi": ["ompi_info", "--version"], "mpi_wrapper": ["mpic++", "--showme", "command"],
        "mpi_transport": ["ompi_info", "--param", "btl", "sm", "--level", "9"],
        "gpu": ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv"],
    }
    details = {}
    for name, cmd in environment_probes.items():
        if name == "gpu" and not shutil.which(cmd[0]):
            details[name] = "nvidia-smi unavailable"
            continue
        process, _ = capture(log, name, cmd, build, required=name != "gpu")
        details[name] = process.stdout if process.returncode == 0 else process.stderr
    cpus = physical_cpus(details["topology"])
    order_seed = 403
    manifest = dict(id=identifier, repetitions=repetitions, logical_cpus_used=cpus,
                    source_sha256=hashes, environment=details, trial_order_seed=order_seed)
    (output / "environment.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    capture(log, "build", ["make", "-j4", "sequential", "mpi_pingpong", "mpi_pipeline", "mpi_hybrid",
                          "CXXFLAGS=-O3 -std=c++17 -fopenmp -Wall -Wextra -Wpedantic",
                          "MPIFLAGS=-O3 -std=c++17 -DOMPI_SKIP_MPICXX -Wall -Wextra -Wpedantic"], build)
    print(f"One hardware thread per physical core: {cpus}", flush=True)
    process, _ = capture(log, "pingpong", mpi_command(2, "mpi_pingpong", []), build,
                         environment(cpus, 1))
    check_placement(process.stderr, cpus, 2, 1)
    (output / "pingpong_raw.csv").write_text(process.stdout, encoding="utf-8")
    points = ping_medians(csv.DictReader(process.stdout.splitlines()))
    print(f"Ping-pong: {len(points)} message sizes, five timings each", flush=True)

    references = {}
    baseline = {}
    with (output / "alignment_raw.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = None
        for n, m in [SIZE, *((16000, 4000 * r) for r in RANKS)]:
            times = []
            for trial in range(1, repetitions + 1):
                config = Config("reference", "sequential", n, m)
                answer, row = alignment(log, build, cpus, config, identifier, trial)
                if references.setdefault((n, m), answer) != answer:
                    raise ValueError(f"Sequential reference changed for {n}x{m}")
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                stream.flush()
                times.append(row["compute_s"])
            baseline[n, m] = median(times)

        configs, model = planned_runs(baseline[SIZE] / math.prod(SIZE), points)
        (output / "model_inputs.json").write_text(json.dumps(model, indent=2) + "\n", encoding="utf-8")
        print(f"Model: integer optimum {model['integer_optimum_rows']} rows", flush=True)
        probe = Config("affinity_probe", "sequential", SCALING_BLOCK, 1024)
        expected, _ = alignment(log, build, cpus, probe, identifier, 0)
        for count in RANKS:
            config = Config("affinity_probe", "mpi_hybrid", SCALING_BLOCK, 1024,
                            1, count, SCALING_BLOCK, HYBRID_TILE)
            answer, _ = alignment(log, build, cpus, config, identifier, 0, probe=True)
            if answer != expected:
                raise ValueError("Incorrect affinity probe result")

        rng = random.Random(order_seed)
        for trial in range(1, repetitions + 1):
            for config in rng.sample(configs, len(configs)):
                answer, row = alignment(log, build, cpus, config, identifier, trial)
                if answer != references[config.n, config.m]:
                    raise ValueError(f"Incorrect result: {config}, trial {trial}, got {answer}")
                writer.writerow(row)
                stream.flush()
            print(f"Trial {trial}/{repetitions}: {len(configs)} verified configurations", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "mpi_phase3")
    parser.add_argument("--id", type=int, default=1005699)
    parser.add_argument("--repetitions", type=int, default=5)
    args = parser.parse_args()
    if args.repetitions < 5 or not 0 <= args.id < 2 ** 32:
        parser.error("use at least five repetitions and a uint32 ID")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(prefix="sw-mpi-phase3-") as directory:
        run(Path(directory), output, args.id, args.repetitions)


if __name__ == "__main__":
    main()
