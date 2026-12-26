#!/usr/bin/env python3
"""Calculate launch and GPU timeline statistics from genuine Nsight exports."""

import csv
from pathlib import Path
import sqlite3
from statistics import median
import sys


def summarize(database):
    with sqlite3.connect(database.as_uri() + "?mode=ro", uri=True) as db:
        tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "CUPTI_ACTIVITY_KIND_KERNEL" not in tables:
            return None
        kernels = db.execute(
            "SELECT start, end FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start"
        ).fetchall()
        if not kernels:
            return None
        wave = db.execute("""
            SELECT blockX * blockY * blockZ, registersPerThread, staticSharedMemory
            FROM CUPTI_ACTIVITY_KIND_KERNEL
            GROUP BY shortName, blockX, blockY, blockZ, registersPerThread, staticSharedMemory
            ORDER BY COUNT(*) DESC LIMIT 1
        """).fetchone()
        launches = db.execute("""
            SELECT r.end - r.start
            FROM CUPTI_ACTIVITY_KIND_RUNTIME AS r
            JOIN StringIds AS s ON s.id = r.nameId
            WHERE s.value LIKE 'cudaLaunchKernel%'
        """).fetchall() if "CUPTI_ACTIVITY_KIND_RUNTIME" in tables else []
        peak = None
        if {"CUDA_GPU_MEMORY_USAGE_EVENTS", "ENUM_CUDA_DEV_MEM_EVENT_OPER"} <= tables:
            current = peak = 0
            operations = db.execute("""
                SELECT m.bytes, e.label
                FROM CUDA_GPU_MEMORY_USAGE_EVENTS AS m
                JOIN ENUM_CUDA_DEV_MEM_EVENT_OPER AS e ON e.id = m.memoryOperationType
                ORDER BY m.start
            """)
            for size, operation in operations:
                if operation == "Allocation":
                    current += size
                elif operation == "Deallocation":
                    current -= size
                peak = max(peak, current)
            if peak == 0:
                peak = None
        copies = {}
        if {"CUPTI_ACTIVITY_KIND_MEMCPY", "ENUM_CUDA_MEMCPY_OPER"} <= tables:
            copies = dict(db.execute("""
                SELECT e.label, 1000.0 * SUM(m.bytes) / SUM(m.end - m.start)
                FROM CUPTI_ACTIVITY_KIND_MEMCPY AS m
                JOIN ENUM_CUDA_MEMCPY_OPER AS e ON e.id = m.copyKind
                GROUP BY e.label
            """))

    active = 0
    start, end = kernels[0]
    for left, right in kernels[1:]:
        if left > end:
            active += end - start
            start = left
        end = max(end, right)
    active += end - start
    span = end - kernels[0][0]
    return dict(config=database.stem, kernel_count=len(kernels),
                median_kernel_us=median(end - start for start, end in kernels) / 1000,
                kernel_active_ms=active / 1e6, first_to_last_kernel_ms=span / 1e6,
                inter_kernel_idle_ms=(span - active) / 1e6,
                kernel_timeline_coverage_pct=100 * active / span,
                launch_api_calls=len(launches),
                median_launch_api_us=median(row[0] for row in launches) / 1000 if launches else None,
                total_launch_api_ms=sum(row[0] for row in launches) / 1e6 if launches else None,
                gpu_traced_peak_alloc_bytes=peak, wave_threads_per_block=wave[0],
                wave_registers_per_thread=wave[1], wave_static_shared_bytes=wave[2],
                host_to_device_copy_mb_s=copies.get("Host-to-Device"),
                device_to_host_copy_mb_s=copies.get("Device-to-Host"))


def nvml_summary(path):
    name = path.name.removesuffix(".nvml.csv")
    start, end = path.with_name(f"{name}.nvml.window").read_text().splitlines()
    log = path.with_name(f"{name}.nvml.log").read_text()
    if not log.rstrip().endswith("exit=0"):
        return []
    devices = {}
    with path.open(newline="") as file:
        for timestamp, index, utilization in csv.reader(file, skipinitialspace=True):
            if start <= timestamp <= end and utilization.isdecimal():
                devices.setdefault(index, []).append(int(utilization))
    return [dict(config=name, gpu_index=index, samples=len(values),
                 median_gpu_util_pct=median(values), peak_gpu_util_pct=max(values))
            for index, values in devices.items()]


def write_summary(path, rows):
    if rows:
        with path.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    summaries = [row for path in sorted(root.glob("*.sqlite")) if (row := summarize(path))]
    write_summary(root / "systems_summary.csv", summaries)
    nvml = [row for path in sorted(root.glob("*.nvml.csv")) for row in nvml_summary(path)]
    write_summary(root / "nvml_summary.csv", nvml)
    reports = sum(path.stat().st_size > 0 for path in root.glob("*.ncu-rep"))
    denied = sum("ERR_NVGPUCTRPERM" in path.read_text(errors="replace")
                 for path in root.glob("*.compute.log"))
    print(f"Nsight Systems CUDA timelines: {len(summaries)}")
    print(f"Nsight Compute reports: {reports}; counter permission errors: {denied}")
    print(f"NVML utilization series: {len(nvml)}")
