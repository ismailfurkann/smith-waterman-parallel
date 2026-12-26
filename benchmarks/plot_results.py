#!/usr/bin/env python3
"""Plot the measured runtime, scaling and CPU efficiency from the summary CSV."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LABELS = {
    "sequential": "Sequential", "openmp_diagonal": "OpenMP diagonal",
    "openmp_tiled": "OpenMP tiled", "mpi_pipeline": "MPI pipeline",
    "mpi_hybrid": "MPI + OpenMP", "cuda_tiled": "CUDA tiled",
}
COLORS = ["#475569", "#0369a1", "#0f766e", "#a34b17", "#8055a3", "#9d354e"]


def configuration(row):
    method = row["method"]
    if method == "mpi_hybrid":
        return f'{row["ranks"]} ranks × {row["threads"]} threads'
    if method == "mpi_pipeline":
        return f'{row["ranks"]} ranks'
    if method == "cuda_tiled":
        return f'{row["tile"]} × {row["tile"]} tile'
    if method.startswith("openmp"):
        return f'{row["threads"]} threads'
    return ""


def save(figure, directory, name):
    for extension in ("png", "svg"):
        figure.savefig(directory / f"{name}.{extension}", dpi=165, bbox_inches="tight")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=Path("results"))
    args = parser.parse_args()
    with (args.directory / "alignment_summary.csv").open(encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    size = f'{int(rows[0]["n"]):,} × {int(rows[0]["m"]):,}'
    trials = rows[0]["trials"]
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "font.size": 10, "axes.axisbelow": True})
    colors = dict(zip(LABELS, COLORS))
    labels = [f'{LABELS[r["method"]]}  {configuration(r)}'.strip() for r in rows]
    y = list(range(len(rows)))
    chart, axes = plt.subplots(1, 2, figsize=(12, 9), sharey=True, layout="constrained")
    chart.suptitle(f"Smith–Waterman runtime at {size} cells", fontsize=17, fontweight="bold")
    for ax, metric, title in zip(axes, ("compute", "total"),
                                 ("Reported compute phase", "End-to-end wall time")):
        x = [float(r[f"mean_{metric}_s"]) for r in rows]
        error = [float(r[f"{metric}_sd_s"]) for r in rows]
        ax.barh(y, x, color=[colors[r["method"]] for r in rows], height=0.68)
        ax.errorbar(x, y, xerr=error, fmt="none", ecolor="#253345", capsize=2, linewidth=0.8)
        ax.set(xlim=(0, None), xlabel=f"Seconds (mean of {trials} runs ± 1 SD)", title=title)
        ax.grid(axis="x", alpha=0.22)
    axes[0].set_yticks(y, labels)
    axes[0].invert_yaxis()
    save(chart, args.directory, "runtime_comparison")

    chart, axes = plt.subplots(1, 2, figsize=(11.5, 4.7), layout="constrained")
    chart.suptitle(f"CPU scaling at {size} cells", fontsize=17, fontweight="bold")
    for ax, metric, title in zip(axes, ("compute_speedup", "compute_efficiency"),
                                 ("Speedup over sequential", "Speedup per CPU worker")):
        ax.axhline(1, color="#7b8794", linewidth=1, linestyle="--")
        for method in list(LABELS)[1:5]:
            group = sorted((r for r in rows if r["method"] == method),
                           key=lambda row: int(row["cpu_workers"]))
            x = [int(r["cpu_workers"]) for r in group]
            y = [float(r[metric]) for r in group]
            if method == "mpi_hybrid":
                ax.scatter(x, y, label=LABELS[method], color=colors[method], marker="D")
            else:
                ax.plot(x, y, ".-", label=LABELS[method], color=colors[method])
        ax.set(xscale="log", xticks=[1, 2, 4, 8, 16], ylim=(0, None),
               title=title, xlabel="MPI ranks × OpenMP threads")
        ax.set_xticklabels([1, 2, 4, 8, 16])
        ax.minorticks_off()
        ax.grid(alpha=0.2)
    axes[0].legend(loc="best", frameon=False)
    save(chart, args.directory, "cpu_scaling")


if __name__ == "__main__":
    main()
