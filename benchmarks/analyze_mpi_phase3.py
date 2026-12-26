#!/usr/bin/env python3
"""Validate Phase 3 raw data and regenerate its CSV summaries and figures."""

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from run_mpi_phase3 import (
    Config, RANK_MASK, RANKS, ROOT, affine_fit, model_time, ping_medians, planned_runs,
)


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save(output, stem, figure):
    for ext in ("png", "svg"):
        figure.savefig(output / f"{stem}.{ext}", dpi=165, bbox_inches="tight")
    plt.close(figure)


def communication(output, points, model):
    low, high = model["fit_min_bytes"], model["fit_max_bytes"]
    ranges = {
        "full_range": points,
        "pipeline_range": [(n, t) for n, t in points if low <= n <= high],
        "small_messages": [(n, t) for n, t in points if low <= n <= 2048],
    }
    fits = {}
    for name, samples in ranges.items():
        alpha, beta = affine_fit(samples)
        errors = [t - (alpha + beta * n) for n, t in samples]
        fits[name] = dict(fit=name, min_bytes=samples[0][0], max_bytes=samples[-1][0],
                          n_sizes=len(samples), alpha_s=alpha, beta_s_per_byte=beta,
                          bandwidth_GB_per_s=1e-9 / beta if beta > 0 else None,
                          rmse_s=math.sqrt(sum(x * x for x in errors) / len(errors)),
                          alpha_positive=alpha > 0, beta_positive=beta > 0)
    write_csv(output / "pingpong_fits.csv", list(fits.values()))
    rows = []
    for size, seconds in points:
        row = dict(bytes=size, median_s=seconds)
        for name, fit in fits.items():
            inside = fit["min_bytes"] <= size <= fit["max_bytes"]
            row[f"{name}_s"] = fit["alpha_s"] + fit["beta_s_per_byte"] * size if inside else None
        rows.append(row)
    write_csv(output / "pingpong_medians.csv", rows)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), layout="constrained")
    x = [r["bytes"] for r in rows]
    for ax in axes:
        ax.plot(x, [r["median_s"] * 1e6 for r in rows], "o", ms=4, color="#234f83",
                label="Median (5 trials)")
        ax.set(xscale="log", xlabel="Message size (bytes)", ylabel="One-way time (µs)")
        ax.grid(alpha=.23)
    axes[0].plot(x, [r["full_range_s"] * 1e6 for r in rows], color="#b74325",
                 label="Full-range fit")
    axes[0].axhline(0, color="0.45", ls=":", lw=1)
    axes[0].set(yscale="symlog", title="1 B–16 MiB (signed scale)")
    for name, color, label in [
        ("pipeline_range", "#228067", "Pipeline-range fit"),
        ("small_messages", "#79518f", "Small-message fit"),
    ]:
        values = [r for r in rows if r[f"{name}_s"] is not None]
        axes[1].plot([r["bytes"] for r in values], [r[f"{name}_s"] * 1e6 for r in values],
                     color=color, label=label)
    local_us = [t * 1e6 for n, t in points if low <= n <= high]
    axes[1].set(xlim=(low * .9, high * 1.1), ylim=(0, max(local_us) * 1.15),
                title="Pipeline message range")
    for ax in axes:
        ax.legend(fontsize=8)
    fig.suptitle("MPI ping-pong · one host, separate physical cores")
    save(output, "pingpong_fit", fig)


def summarized(output, raw, manifest, points, model):
    numbers = ("n", "m", "ranks", "threads", "block", "tile", "id", "trial",
               "best", "i", "j", "checksum")
    groups = defaultdict(list)
    for row in raw:
        for key in numbers:
            row[key] = int(row[key])
        for key in ("compute_s", "wall_s"):
            row[key] = float(row[key])
            if not math.isfinite(row[key]) or row[key] <= 0:
                raise ValueError(f"Invalid time in {row}")
        config = Config(**{key: row[key] for key in Config.__dataclass_fields__})
        groups[config].append(row)

    summaries = []
    references = {}
    answers = {}
    unique_trials = list(range(1, manifest["repetitions"] + 1))
    for config, rows in sorted(groups.items(), key=lambda item: item[0].experiment != "reference"):
        if sorted(row["trial"] for row in rows) != unique_trials:
            raise ValueError(f"Missing or repeated trials for {config}")
        case = (config.n, config.m)
        found = {tuple(r[k] for k in ("best", "i", "j", "checksum")) for r in rows}
        if len(found) != 1 or {r["id"] for r in rows} != {manifest["id"]}:
            raise ValueError(f"Inconsistent answers or IDs in {config}")
        compute = median(r["compute_s"] for r in rows)
        wall = median(r["wall_s"] for r in rows)
        if config.experiment == "reference":
            answers[case] = found
            references[case] = compute, wall
        if answers[case] != found:
            raise ValueError(f"Wrong answer in {config}")
        seq, seq_wall = references[case]
        cores = config.ranks * config.threads
        cells = config.n * config.m
        summaries.append(dict(**config.__dict__, id=manifest["id"], trials=len(rows),
                              physical_cores=cores, cells_per_rank=cells // config.ranks,
                              median_compute_s=compute, min_compute_s=min(r["compute_s"] for r in rows),
                              max_compute_s=max(r["compute_s"] for r in rows), median_wall_s=wall,
                              serial_compute_s=seq, speedup_vs_serial=seq / compute,
                              efficiency_vs_serial=seq / compute / cores,
                              wall_speedup_vs_serial=seq_wall / wall,
                              gcups=cells / compute / 1e9, wall_gcups=cells / wall / 1e9))
    model_case = (model["n"], model["m"])
    configs, expected_model = planned_runs(references[model_case][0] / math.prod(model_case), points)
    if expected_model != model or set(configs) != {k for k in groups if k.experiment != "reference"}:
        raise ValueError("Measured configuration does not match the precomputed plan.")
    write_csv(output / "alignment_summary.csv", summaries)
    return summaries


def prediction_plot(output, rows, model):
    def predict(b):
        return model_time(model["n"], model["m"], model["ranks"], b,
                          model["tc_s_per_cell"], model["alpha_s"], model["beta_s_per_byte"])

    data = []
    for row in sorted(rows, key=lambda r: r["block"]):
        predicted = predict(row["block"])
        measured = row["median_compute_s"]
        data.append(dict(**row, messages_bytes=model["int_bytes"] * (row["block"] + 1),
                         predicted_s=predicted, measured_minus_predicted_s=measured - predicted,
                         relative_error_pct=100 * (predicted - measured) / measured))
    write_csv(output / "block_height_comparison.csv", data)
    x = [r["block"] for r in data]
    y = [r["median_compute_s"] for r in data]
    low = [t - r["min_compute_s"] for t, r in zip(y, data)]
    high = [r["max_compute_s"] - t for t, r in zip(y, data)]
    fig, ax = plt.subplots(figsize=(8.8, 4.6), layout="constrained")
    ax.errorbar(x, y, yerr=[low, high], fmt="o-", color="#234f83", capsize=3,
                label="Measured median (min–max)")
    ax.plot(x, [r["predicted_s"] for r in data], "s--", color="#b74325",
            label="Predicted pipeline time")
    optimum = model["integer_optimum_rows"]
    ax.axvline(optimum, color="#b74325", alpha=.7, ls=":", label=f"Predicted optimum = {optimum}")
    measured_best = min(data, key=lambda row: row["median_compute_s"])
    ax.scatter(measured_best["block"], measured_best["median_compute_s"], s=90,
               facecolors="none", edgecolors="#228067", linewidth=2, zorder=5,
               label=f"Lowest measured median = {measured_best['block']}")
    ax.set(xscale="log", xlabel="Block height (rows)", ylabel="Time (s)",
           title=f"MPI pipeline · {model['n']:,} × {model['m']:,}, {model['ranks']} ranks")
    ax.grid(alpha=.24)
    ax.legend()
    save(output, "block_height_model", fig)


def scaling_plots(output, cases):
    for kind in ("strong", "weak"):
        rows = sorted((r for r in cases if r["experiment"] == kind), key=lambda r: r["ranks"])
        assert [row["ranks"] for row in rows] == list(RANKS)
        assert len({(r["n"], r["m"]) if kind == "strong" else r["cells_per_rank"] for r in rows}) == 1
        base = rows[0]["median_compute_s"]
        for row in rows:
            work_factor = row["ranks"] if kind == "weak" else 1
            row["scaling_speedup"] = work_factor * base / row["median_compute_s"]
            row["scaling_efficiency"] = row["scaling_speedup"] / row["ranks"]
        write_csv(output / f"{kind}_scaling.csv", rows)
        r = list(RANKS)
        cpu = rows[0]
        workload = (f"{cpu['n']:,} × {cpu['m']:,} fixed" if kind == "strong"
                    else f"{cpu['cells_per_rank']:,} cells per rank")
        fig, axes = plt.subplots(2, 2, figsize=(10, 6.2), layout="constrained", sharex=True)
        for ax, field, title, ideal in [
            (axes[0, 0], "median_compute_s", "Median compute time (s)",
             [base / p for p in r] if kind == "strong" else [base] * len(r)),
            (axes[0, 1], "speedup_vs_serial", "Speedup (sequential baseline)", r),
            (axes[1, 0], "efficiency_vs_serial", "Efficiency (sequential baseline)", [1] * len(r)),
            (axes[1, 1], "gcups", "Throughput (GCUPS)", None),
        ]:
            ax.plot(r, [row[field] for row in rows], "o-", color="#234f83", label="Measured")
            if ideal is not None:
                ax.plot(r, ideal, "--", color="0.55", label="Ideal")
            ax.set(xticks=r, title=title)
            ax.grid(alpha=.24)
        for ax, field in [(axes[0, 1], "scaling_speedup"), (axes[1, 0], "scaling_efficiency")]:
            ax.plot(r, [row[field] for row in rows], "s:", color="#228067",
                    label="MPI 1-rank baseline")
            ax.legend(fontsize=8)
        axes[0, 0].legend(fontsize=8)
        for ax in axes[1]:
            ax.set_xlabel("MPI ranks on physical cores")
        fig.suptitle(f"MPI {kind} scaling · {workload}")
        save(output, f"{kind}_scaling", fig)


def hybrid_plot(output, rows):
    budgets = defaultdict(dict)
    for row in rows:
        budgets[row["physical_cores"]][row["method"]] = row
    pairs = []
    for cores, methods in sorted(budgets.items()):
        mpi, hybrid = methods["mpi_pipeline"], methods["mpi_hybrid"]
        assert mpi["ranks"] == hybrid["threads"] == cores and hybrid["ranks"] == 1
        pairs.append(dict(physical_cores=cores, pure_ranks=mpi["ranks"], hybrid_ranks=1,
                          hybrid_threads=hybrid["threads"], trials=hybrid["trials"],
                          n=mpi["n"], m=mpi["m"], id=mpi["id"], block=mpi["block"],
                          hybrid_tile=hybrid["tile"], mpi_compute_s=mpi["median_compute_s"],
                          hybrid_compute_s=hybrid["median_compute_s"], mpi_wall_s=mpi["median_wall_s"],
                          hybrid_wall_s=hybrid["median_wall_s"], mpi_gcups=mpi["gcups"],
                          hybrid_gcups=hybrid["gcups"],
                          hybrid_compute_speedup=mpi["median_compute_s"] / hybrid["median_compute_s"],
                          hybrid_wall_speedup=mpi["median_wall_s"] / hybrid["median_wall_s"]))
    write_csv(output / "hybrid_comparison.csv", pairs)
    cores = [r["physical_cores"] for r in pairs]
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.1), layout="constrained")
    for ax, metric, title in zip(axes, ("compute", "wall"), ("Compute phase", "End to end")):
        ax.plot(cores, [r[f"mpi_{metric}_s"] for r in pairs], "o-", label="Pure MPI",
                color="#234f83")
        ax.plot(cores, [r[f"hybrid_{metric}_s"] for r in pairs], "s-", label="One rank + OpenMP",
                color="#228067")
        ax.set(xticks=cores, xlabel="Equal physical core budget", ylabel="Median time (s)", title=title)
        ax.grid(alpha=.24)
        ax.legend(fontsize=8)
    fig.suptitle("MPI vs. MPI + OpenMP · one socket, one hardware thread per core")
    save(output, "hybrid_comparison", fig)


def placement(output):
    placements = {}
    threads = []
    for line in (output / "commands.jsonl").read_text(encoding="utf-8").splitlines():
        command = json.loads(line)
        label = command["label"].rsplit("/", 1)[0]
        for rank, host, cpus in RANK_MASK.findall(command["stderr"]):
            key = label, int(rank)
            record = dict(config=label, rank=int(rank), host=host, allowed_logical_cpus=cpus)
            if placements.setdefault(key, record) != record:
                raise ValueError(f"Placement changed during {label}")
        for rank, thread, cpu in re_threads(command["stderr"]):
            threads.append(dict(config=label, rank=rank, openmp_thread=thread, actual_cpu=cpu))
    write_csv(output / "rank_placement.csv", list(placements.values()))
    write_csv(output / "openmp_affinity.csv", threads)


def re_threads(stderr):
    return (line.removeprefix("openmp rank=").replace("thread=", "").replace("cpu=", "").split()
            for line in stderr.splitlines() if line.startswith("openmp rank="))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=ROOT / "results" / "mpi_phase3")
    output = parser.parse_args().directory
    manifest = json.loads((output / "environment.json").read_text(encoding="utf-8"))
    model = json.loads((output / "model_inputs.json").read_text(encoding="utf-8"))
    points = ping_medians(read_csv(output / "pingpong_raw.csv"))
    raw = read_csv(output / "alignment_raw.csv")
    cases = summarized(output, raw, manifest, points, model)
    communication(output, points, model)
    prediction_plot(output, [r for r in cases if r["experiment"] == "block_height"], model)
    scaling_plots(output, cases)
    hybrid_plot(output, [r for r in cases if r["experiment"] == "hybrid"])
    placement(output)
    print(f"Verified and summarized {len(raw)} alignment runs and {len(points)} ping-pong sizes.")


if __name__ == "__main__":
    main()
