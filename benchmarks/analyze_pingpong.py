
import csv
from statistics import median
from pathlib import Path

root = Path(__file__).resolve().parent.parent
logs = root / "logs"

measurements = {}

with open(logs / "mpi_pingpong.csv") as file:
    reader = csv.DictReader(file)

    for row in reader:
        size = int(row["bytes"])
        time = float(row["one_way_seconds"])

        measurements.setdefault(size, []).append(time)

data = sorted(
    (size, median(times))
    for size, times in measurements.items()
)

def fit(points):
    count = len(points)

    mean_x = sum(x for x, y in points) / count
    mean_y = sum(y for x, y in points) / count

    numerator = sum(
        (x - mean_x) * (y - mean_y)
        for x, y in points
    )

    denominator = sum(
        (x - mean_x) ** 2
        for x, y in points
    )

    beta = numerator / denominator
    alpha = mean_y - beta * mean_x

    return alpha, beta

# All measured message sizes.
alpha, beta = fit(data)

print("Full range model:")
print(f"Alpha: {alpha:.12e} seconds")
print(f"Beta: {beta:.12e} seconds/byte")

# Model for smaller pipeline messages.
local_data = [(x, y) for x, y in data if x <= 32768]

local_alpha, local_beta = fit(local_data)

print("\nPipeline range model (1 B - 32 KiB):")
print(f"Alpha: {local_alpha:.12e} seconds")
print(f"Beta: {local_beta:.12e} seconds/byte")
print(f"Latency: {local_alpha * 1e6:.6f} microseconds")
print(f"Bandwidth: {1 / local_beta / 1e9:.6f} GB/s")

with open(logs / "mpi_pingpong_fit.csv", "w", newline="") as file:
    writer = csv.writer(file)

    writer.writerow([
        "bytes",
        "measured_seconds",
        "full_predicted_seconds",
        "local_predicted_seconds"
    ])

    for size, time in data:
        writer.writerow([
            size,
            time,
            alpha + beta * size,
            local_alpha + local_beta * size
            if size <= 32768 else ""
        ])
