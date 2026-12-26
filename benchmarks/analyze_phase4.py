#!/usr/bin/env python3
"""Summarize verified raw trials and plot the Phase 4 comparisons."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from run_alignment import write_csv


LABELS = {
    "sequential": "Sequential", "openmp_diagonal": "OpenMP anti-diagonal",
    "openmp_tiled": "OpenMP tiled", "mpi_pipeline": "MPI pipeline",
    "mpi_hybrid": "MPI + OpenMP", "cuda_naive": "CUDA naive",
    "cuda_tiled": "CUDA tiled", "cuda_optimized": "CUDA optimized",
}
COLORS = ["#135d80", "#c07b24", "#387b62", "#905186", "#5a6393"]


def summarize(path):
    groups = defaultdict(list)
    keys = ("workload", "n", "m", "id", "method", "ranks", "threads", "block", "tile")
    with path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            groups[tuple(row[key] for key in keys)].append(row)
    rows = []
    for key, samples in groups.items():
        refs = groups[(*key[:4], "sequential", "1", "1", "0", "0")]
        answers = {tuple(row[field] for field in ("best", "i", "j", "checksum"))
                   for row in samples + refs}
        if len({row["trial"] for row in samples}) != len(samples) or len(samples) < 5:
            raise ValueError(f"Fewer than five independent trial records: {key}")
        if len(answers) != 1 or len(samples) != len(refs):
            raise ValueError(f"Inconsistent results or sample counts: {key}")
        compute = median(float(row["compute_s"]) for row in samples)
        wall = median(float(row["wall_s"]) for row in samples)
        base_compute = median(float(row["compute_s"]) for row in refs)
        base_wall = median(float(row["wall_s"]) for row in refs)
        cells = int(key[1]) * int(key[2])
        best, i, j, checksum = answers.pop()
        rows.append(dict(zip(keys, key)) | dict(
            trials=len(samples), median_compute_s=compute, median_wall_s=wall,
            compute_speedup=base_compute / compute, wall_speedup=base_wall / wall,
            compute_gcups=cells / 1e9 / compute, wall_gcups=cells / 1e9 / wall,
            host_peak_rss_kib=max(int(row["host_peak_rss_kib"]) for row in samples),
            gpu_requested_bytes=samples[0]["gpu_requested_bytes"],
            best=best, i=i, j=j, checksum=checksum))
    return rows


def save(fig, output, name):
    for extension in ("png", "svg"):
        fig.savefig(output / f"{name}.{extension}", dpi=160, bbox_inches="tight")
    plt.close(fig)


def cuda_label(row):
    tile = int(row["tile"])
    return f"{LABELS[row['method']]} {tile}" if tile else LABELS[row["method"]]


def cuda_plots(rows, output):
    labels = ["CUDA naive", "CUDA tiled 32", "CUDA tiled 64",
              "CUDA optimized 32", "CUDA optimized 64"]
    workloads = {}
    for row in rows:
        if row["method"].startswith("cuda_"):
            key = (int(row["n"]), int(row["m"]), int(row["id"]))
            workloads.setdefault(key, {})[cuda_label(row)] = row
    keys = sorted(workloads)
    x = list(range(len(keys)))
    fig, ax = plt.subplots(figsize=(10, 4.7), layout="constrained")
    for label, color in zip(labels, COLORS):
        ax.plot(x, [workloads[key][label]["compute_gcups"] for key in keys],
                marker="o", label=label, color=color)
    ax.set_xticks(x, [f"{n:,} × {m:,}\nID {identifier}" for n, m, identifier in keys])
    ax.set(title="CUDA throughput by workload", ylabel="GCUPS · CUDA event interval", yscale="log")
    ax.legend(ncols=3)
    ax.grid(axis="y", alpha=.22)
    save(fig, output, "cuda_throughput")

    large_key = next(key for key in keys if key[:2] == (100000, 100000))
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    for ax, metric, ylabel in zip(axes, ("compute_gcups", "median_wall_s"),
                                 ("GCUPS · CUDA event interval", "Process wall time (s)")):
        for method, color in (("CUDA tiled", COLORS[0]), ("CUDA optimized", COLORS[1])):
            ax.plot([32, 64], [workloads[large_key][f"{method} {t}"][metric] for t in (32, 64)],
                    marker="o", label=method, color=color)
        ax.set(xticks=[32, 64], xlabel="Tile edge (cells)", ylabel=ylabel)
        ax.grid(axis="y", alpha=.22)
    axes[0].legend()
    fig.suptitle(f"CUDA tile-size comparison · 100,000 × 100,000 · ID {large_key[2]}")
    save(fig, output, "cuda_tiles")


def openmp_plot(rows, output):
    fig, ax = plt.subplots(figsize=(7.5, 4.5), layout="constrained")
    for method, color in zip(("openmp_diagonal", "openmp_tiled"), COLORS):
        data = sorted((r for r in rows if r["method"] == method), key=lambda r: int(r["threads"]))
        ax.plot([int(r["threads"]) for r in data], [r["compute_speedup"] for r in data],
                marker="o", color=color, label=LABELS[method])
    ax.axhline(1, linestyle="--", color="#555555", label="Sequential baseline")
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8, 16], ["1", "2", "4", "8", "16"])
    ax.set(title="OpenMP speedup · 20,000 × 20,000", xlabel="OpenMP threads",
           ylabel="Sequential compute time / OpenMP compute time", ylim=(0, None))
    ax.grid(axis="y", alpha=.22)
    ax.legend()
    save(fig, output, "openmp_speedup")


def comparison(rows, output):
    chosen = []
    for method in LABELS:
        configs = [row for row in rows if row["method"] == method]
        if method.startswith("openmp_"):
            configs = [min(configs, key=lambda row: row["median_compute_s"])]
        chosen.extend(sorted(configs, key=lambda row: int(row["tile"])))
    write_csv(output / "final_comparison.csv", chosen)
    labels = []
    for row in chosen:
        label = cuda_label(row)
        if row["method"].startswith("openmp_"):
            label = f"{LABELS[row['method']]} ({row['threads']}T)"
        if row["method"].startswith("mpi_"):
            label += f" ({row['ranks']}R × {row['threads']}T)"
        labels.append(label)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.4), sharey=True, layout="constrained")
    for ax, metric, xlabel in zip(axes, ("compute_gcups", "wall_speedup"),
                                 ("Compute GCUPS", "End-to-end speedup vs sequential")):
        bars = ax.barh(labels, [row[metric] for row in chosen], color=COLORS[0])
        ax.bar_label(bars, fmt="%.2f", padding=3)
        ax.margins(x=.19)
        ax.set_xlabel(xlabel)
        ax.grid(axis="x", alpha=.22)
        ax.set_axisbelow(True)
    axes[0].invert_yaxis()
    fig.suptitle(f"Alignment performance · 20,000 × 20,000 · ID {rows[0]['id']}")
    save(fig, output, "final_comparison")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    output = parser.parse_args().output
    summary = summarize(output / "trials.csv")
    write_csv(output / "summary.csv", summary)
    common = [row for row in summary if row["workload"] == "comparison"]
    write_csv(output / "openmp_summary.csv", [row for row in common
                                              if row["method"].startswith("openmp_")])
    cuda_plots(summary, output)
    openmp_plot(common, output)
    comparison(common, output)
