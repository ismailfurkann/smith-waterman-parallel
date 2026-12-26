# Smith–Waterman Parallel Sequence Alignment

This Advanced Programming project computes the best local alignment score for two reproducible sequences. It compares a sequential reference with OpenMP, MPI, CUDA, and hybrid MPI + OpenMP implementations.

## Algorithm

Let `H[i,j]` be the best local alignment score ending at positions `i` and `j`. Set row zero and column zero to zero, and compute each remaining cell as follows.

```text
H[i,j] = max(0,
             H[i-1,j-1] + substitution(A[i], B[j]),
             H[i-1,j]   + gap,
             H[i,j-1]   + gap)
```

The zero term lets an alignment restart at any cell. Each implementation fills **N × M** cells and returns the maximum score, the earliest maximum in row-major order, and the sum of all scores modulo 2³². Positions are 1-based. All programs use the same deterministic `A/C/G/T` generator and the original eight scoring presets selected by `ID % 8`. The programs generate sequences from `N M ID`.

| Program | How the matrix is evaluated |
|---|---|
| `sequential` | Row order with two rolling rows |
| `openmp_diagonal` | Parallel cells on each anti-diagonal, retaining three diagonals |
| `openmp_tiled` | Parallel tiles on each tile anti-diagonal, with rolling borders and sequential cells inside each tile |
| `mpi_pipeline` | Vertical strips split across ranks. Ranks pass a right boundary to the next rank for each row block |
| `mpi_hybrid` | MPI pipeline with OpenMP tile wavefronts inside each rank's row block. Tiles reuse row and column boundaries and each worker keeps two local DP rows. The main thread makes all MPI calls |
| `cuda_naive` | One CUDA thread per cell and one kernel per cell anti-diagonal, with three rolling diagonals in global memory |
| `cuda_tiled` | One CUDA block per tile, a kernel per tile anti-diagonal, and three waves of rolling borders in global memory |
| `cuda_optimized` | Tiled DP with the tile's B characters staged in shared memory and each thread's A character kept in a register |
| `mpi_pingpong` | Separate two-rank point-to-point timing experiment |

## Build on Linux or WSL 2

For a sequential-only build on Ubuntu, install `build-essential` and run `make sequential`. The OpenMP compiler runtime is used for the sequential timer. To build all CPU versions and run the Python tests, install Open MPI and Python as well.

```bash
sudo apt update
sudo apt install build-essential openmpi-bin libopenmpi-dev python3 python3-venv time
make -j sequential openmp_diagonal openmp_tiled mpi_pipeline mpi_hybrid mpi_pingpong
```

For CUDA under WSL 2, use the NVIDIA Windows GPU driver and install the CUDA Toolkit in the Ubuntu distribution. The build machine used CUDA 13.2.1 and targeted `sm_86` for the RTX 3070 Laptop GPU. Select the architecture for your GPU when passing `-arch`. See the [NVIDIA CUDA on WSL guide](https://docs.nvidia.com/cuda/wsl-user-guide/index.html) and [CUDA Toolkit installation guide](https://docs.nvidia.com/cuda/archive/13.2.1/cuda-installation-guide-linux/index.html).

```bash
nvidia-smi
nvcc --version
make cuda NVCCFLAGS='-O3 -std=c++17 -arch=sm_86'
```

`make clean` removes the generated executables. For a toolkit outside `PATH`, pass `NVCC=/path/to/cuda/bin/nvcc` to Make. Unpacked redistributable toolkits may also require their `lib` directory in `LIBRARY_PATH`. [NVIDIA redistribution documentation](https://docs.nvidia.com/cuda/archive/13.2.1/cuda-installation-guide-linux/index.html#tarball-and-zip-archive-deliverables)

## Run

```bash
./sequential 137 113 5
OMP_NUM_THREADS=4 ./openmp_diagonal 137 113 5
OMP_NUM_THREADS=4 ./openmp_tiled 137 113 5 16
mpirun --bind-to none -np 4 ./mpi_pipeline 137 113 5 48
OMP_NUM_THREADS=2 mpirun --bind-to none -np 4 ./mpi_hybrid 137 113 5 48 16
./cuda_naive 137 113 5
./cuda_tiled 137 113 5 32
./cuda_optimized 137 113 5 32
mpirun --bind-to none -np 2 ./mpi_pingpong
```

MPI's extra argument is the row block height. The hybrid takes an additional local tile size. The two tiled CUDA executables accept tile sizes 32 and 64. Use decimal digits for arguments. Dimensions and tuning parameters must be positive, `ID` must fit in `uint32_t`, and the program checks that diagonal indices and the maximum possible score fit in a signed `int`. The output format is `best=... i=... j=... checksum=... time=...`, with time in seconds.

CUDA events time the wavefront kernels and final GPU reduction. Sequence generation, uploads and the copy of the final summary are outside that interval. The GPU computes both endpoint coordinates and the checksum. Naive CUDA keeps a persistent result per block position, while the tiled versions keep one per tile row.

## Verify and benchmark

```bash
for suite in sequential openmp_diagonal openmp_tiled mpi_pipeline; do
  bash "tests/test_$suite.sh"
done
python3 tests/test_alignment_regression.py
python3 tests/test_alignment_regression.py --large
```

The regression suite checks all eight alignment executables against the four official results, edge and tie cases, and invalid arguments. The optional large cases include a known checksum wraparound and a rectangular matrix near the evaluation scale. Set `SW_MPI_LAUNCHER` to use a different MPI launch command.

The original benchmark runner covers sequential, both OpenMP versions, MPI pipeline, hybrid and CUDA tiled. Nsight Systems (`nsys`) or Nsight Compute (`ncu`) is needed to profile the CUDA optimization.

```bash
python3 benchmarks/run_alignment.py verify
python3 benchmarks/run_alignment.py benchmark --size 20000 20000 --id 1005699 --repetitions 5 --output results/legacy_repeat

python3 -m venv .venv
.venv/bin/pip install matplotlib
.venv/bin/python benchmarks/plot_results.py results/legacy_repeat
```

The Python runner accepts `--cpu-only` and a `SW_MPI_LAUNCHER` environment variable for an alternate MPI launch command. Verification covers rectangular inputs, single-row and single-column matrices, zero and tied maxima, partial tiles, multiple ranks including ranks with empty column strips, and a 20,000 × 20,000 case. The original sequential suite also checks four fixed expected outputs. Details are in [the correctness log](results/correctness.log).

Benchmark samples are interleaved and each run checks its score, earliest position, and checksum. The reported compute phase is the DP loop for sequential/OpenMP and the pipeline plus result collectives for MPI/hybrid. The runner also records end-to-end wall time, including process startup, transfers, output, and MPI launcher overhead where applicable. The original runner calculates speedup from mean times and divides it by ranks × threads for CPU efficiency.

The archived Ryzen 7 5800H and RTX 3070 Laptop GPU dataset records five runs for each of 23 configurations from before the CUDA and hybrid updates. Its CUDA compute timer used the host clock around kernel dispatch and synchronization. All 115 samples returned score 59 at (8214, 8263), with checksum 866674980. See the [raw trials](results/alignment_trials.csv), [summary CSV](results/alignment_summary.csv), and [runtime chart](results/runtime_comparison.png).

## MPI experiments

Run on a Linux or WSL host with Open MPI, the CPU build tools, and eight accessible physical cores on one socket. The measurement script builds a clean temporary copy. The analysis script requires Matplotlib. Use a new directory to preserve previous raw records.

```bash
python3 -B benchmarks/run_mpi_phase3.py --output results/mpi_phase3_repeat --id 1005699
.venv/bin/python -B benchmarks/analyze_mpi_phase3.py results/mpi_phase3_repeat
```

The dataset in [results/mpi_phase3](results/mpi_phase3/) includes the exact commands, compiler flags, program output and rank masks (`commands.jsonl`), CPU topology and source hashes (`environment.json`), two raw measurement CSVs, derived CSVs, and five figures. The alignment timer is the program’s `time=` output, which includes the pipeline and result reductions up to local time sampling. Wall time additionally includes launch, affinity setup, sequence generation, startup, and shutdown. Every alignment trial is checked against a sequential run for its input. The default records five trials and shuffles the parallel configurations within each trial with a recorded seed.

- **B1.** The program records half the average round-trip time for each trial. The analysis fits an unweighted line to the median at each message size. It reports the full-range fit, a pipeline-range fit bracketed by measured message sizes, and a small-message fit below the observed shared-memory eager threshold. A nonpositive intercept or slope cannot represent physical latency or inverse bandwidth. A single line over several orders of magnitude can be dominated by the largest messages, and the communication protocol and cache/copy costs can differ across sizes. See [fit coefficients](results/mpi_phase3/pingpong_fits.csv) and the [measured-versus-fitted graph](results/mpi_phase3/pingpong_fit.png).
- **B5.** Strong scaling fixes `32000×32000` cells. Weak scaling fixes 64 million cells per rank by using `N=16000` and `M=4000P`. Every size has a sequential reference. CSV columns give sequential speedup and that speedup divided by the physical core budget. Separate MPI scaling columns use one-rank MPI as the baseline: strong speedup is `T(1)/T(P)`, and weak scaled speedup is `P*T(1)/T(P)`. The corresponding efficiencies divide by `P`. Throughput is `N*M/(10^9 * median_seconds)`. See [strong scaling](results/mpi_phase3/strong_scaling.png) and [weak scaling](results/mpi_phase3/weak_scaling.png).
- **D2.** Pure MPI uses one rank per selected core and the hybrid uses one rank on the socket with one OpenMP thread per selected core. Both use the same logical CPU IDs, with one logical CPU per physical core, at budgets 1, 2, 4, and 8. With block height 256 and tiles of size 32, a block has eight tile rows, allowing an eight-thread local wavefront when there are also at least eight tile columns. Process masks are checked on every run. A separate smoke test records OpenMP thread affinity with the same block and tile heights. The [pilot with tiles of size 128](results/mpi_phase3_attempts/hybrid_tile128/) was kept for traceability. Its two tile rows limited the hybrid to two OpenMP threads. See [rank placement](results/mpi_phase3/rank_placement.csv), [thread affinity](results/mpi_phase3/openmp_affinity.csv), and the [comparison](results/mpi_phase3/hybrid_comparison.csv).

### MPI pipeline model

Let `b` be a candidate block height, `K=ceil(N/b)`, `h_j=min(b,N-j*b)`, and `w_r=floor(M/P) + [r < M mod P]`. Each rank computes a tile strip in `C(j,r)=h_j*w_r*t_c`, with `t_c` measured as the sequential median divided by `N*M`. A boundary contains `h_j+1` MPI integers, including its corner. The model uses `L(j)=α+β*sizeof(int)*(h_j+1)`.

Let `F(j,r)` be the time at which rank `r` finishes computing block `j`. It starts after both of these times:

1. `F(j-1,r)+L(j-1)` when it must first send its previous block to the right. The rightmost rank uses `F(j-1,r)`, and the first block has no previous-block constraint.
2. `F(j,r-1)+L(j)` for ranks with a left neighbor. Rank zero has no incoming boundary.

Thus `F(j,r)=max(ready,arrival)+C(j,r)` and `T(b)=F(K-1,P-1)`. This assumes one link cost on the dependency and holds the sender for that cost. An MPI eager send may return after buffering. Rendezvous timing, overlap, concurrent link contention, memory hierarchy, the pure MPI loop’s different per-cell cost, and the final collectives can all contribute to residuals.

For equal widths, full blocks, and `P>1`, the longest path has `K+P-1` compute stages and `K+P-2` charged transfers. Put `c=(M/P)*t_c`, `q=sizeof(int)*β`, and `a=α+q`. Replacing `K` with `N/b` gives `T(b)=N(c+q)+(P-2)a+Na/b+[(P-1)c+(P-2)q]b`. Setting the derivative to zero yields `b*=sqrt(Na / [(P-1)c+(P-2)q])`. The experiment also minimizes the finite-block recurrence over integer heights within the sweep and measures both candidates. See [measured model inputs](results/mpi_phase3/model_inputs.json) and the [block-height comparison](results/mpi_phase3/block_height_model.png).

In this run the full-range ping-pong intercept was −31.70 µs although all 125 observations were positive. The 64 B–32 KiB fit gave α = 0.522 µs and β = 0.173 ns/B. The measured step near 4 KiB is consistent with the Open MPI shared-memory eager limit recorded in `environment.json`. The small-message fit alone gave α = 0.175 µs. These fits summarize different message ranges. See [the fit CSV](results/mpi_phase3/pingpong_fits.csv).

The sequential cost was 1.321 ns/cell. Both model minimizations selected 21 rows after rounding, where the predicted and measured times were 0.171 and 0.357 s. Among ten measured heights, 32 rows had the lowest median, 0.337 s. Predicted times were 47–52% below the measured medians. The one-rank MPI loop took 1.730 s while sequential took 1.353 s on the same grid, consistent with one source of error in transferring the sequential per-cell cost to MPI. The prediction also omits contention and collective costs, so the residual cannot be attributed to any one mechanism. See [the block-height CSV](results/mpi_phase3/block_height_comparison.csv) and [strong scaling CSV](results/mpi_phase3/strong_scaling.csv).

At four cores the one-rank hybrid took 0.500 s versus 0.575 s for pure MPI. At eight cores pure MPI took 0.365 s and the hybrid took 0.408 s. The one-core result also differs between the two implementations, so the hybrid comparison reflects differences in the compute paths as well as the communication layout. These timings were collected within one host. See [the hybrid comparison CSV](results/mpi_phase3/hybrid_comparison.csv).

## Reproduce Phase 4

On Linux or Ubuntu WSL 2, use GNU Make, GNU time, GCC with OpenMP, Open MPI, the CUDA toolkit and Python 3 with matplotlib. Put the Nsight CLIs on `PATH` or set `NSYS` and `NCU` to their full paths. Run from the repository root.

```bash
SW_NVCCFLAGS='-O3 -std=c++17 -arch=sm_86' bash run_all.sh results/phase4_repeat
```

Choose the CUDA architecture for the test GPU. The student number is **1005699**. The archived student-workload runs also used `ID=1005699`. Confirm the workload ID with the course assignment and set `SW_ID` if a different value applies. `SW_REPETITIONS` defaults to five. Set `SW_REPEAT_MPI=1` to also rerun the Phase 3 campaign and its plots in the new output directory.

When matplotlib is installed in the virtual environment shown above, add `PYTHON=.venv/bin/python` before the `bash run_all.sh` command.

Set `SW_VERIFY_ONLY=1` on the same command to run the clean build and correctness regression. A full run includes the OpenMP tile sweep with five repetitions per size.

The CUDA sweep uses the four public ID 0 workloads and the evaluation-scale 100,000 × 100,000 workload. The unified comparison uses 20,000 × 20,000 cells and the project ID for every method. OpenMP uses core places and close binding with the runtime's default wait policy. The unified CSV selects the fastest median compute configuration for each OpenMP method and includes both CUDA tile sizes. Compute time covers the DP loop for sequential/OpenMP, the pipeline and result reductions for MPI, and the CUDA event interval including final GPU reduction. Wall time covers the measured command with its process startup, final output and teardown. MPI wall time includes the launcher. Host memory is the maximum peak RSS among measured processes and trials. GPU requested bytes count the live application device buffers and exclude driver context memory, allocator overhead and per-block shared memory.

Nsight Systems records the CUDA timeline separately from the timing runs. Its activity coverage divides the union of kernel intervals by the first-to-last kernel span. Host launch API time, queue time and GPU kernel time can overlap. The script also samples device-wide GPU utilization with `nvidia-smi` during separate evaluation-scale runs. Nsight Compute selects a full-width wave for each configuration.

If the WSL profiler reports `ERR_NVGPUCTRPERM`, open **NVIDIA Control Panel** as a Windows administrator. Enable **Desktop → Enable Developer Settings**, then select **Developer → Manage GPU Performance Counters → Allow access to the GPU performance counters to all users** and click **Apply**. Rerun profiling from Ubuntu using a fresh output directory. [NVIDIA counter permissions](https://developer.nvidia.com/ERR_NVGPUCTRPERM)

On the measurement machine, the NVIDIA packages and matplotlib were extracted into the Ubuntu user's cache. To use those tools in a new WSL shell:

```bash
p="$HOME/.cache/sw-phase4-tools"
export PATH="$p/cuda/bin:$PATH" LIBRARY_PATH="$p/cuda/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
export PYTHONPATH="$p/python${PYTHONPATH:+:$PYTHONPATH}"
export NSYS="$p/nsight/opt/nvidia/nsight-systems/2025.6.3/bin/nsys"
export NCU="$p/nsight/opt/nvidia/nsight-compute/2026.1.1/ncu"
```

```bash
SW_PROFILE_ONLY=1 SW_NVCCFLAGS='-O3 -std=c++17 -arch=sm_86' \
  bash run_all.sh results/phase4_profile_new
```

## Repository layout

- `src/` holds the implementations and common workload definition.
- `tests/` holds the regression suites and demonstration script.
- `benchmarks/` holds the comparison runner, plots, and earlier benchmark scripts.
- `logs/` holds historical project measurements.
- `results/` holds the fresh compilation, environment, verification and timing records, and the exported plots.
- [Final report and AI-use appendix](report/Smith_Waterman_Report.pdf) describe the designs, measured performance, and limitations.
- [Final Nsight runs](results/phase4_profile_retry/profiles/) contain the original `.nsys-rep` and `.ncu-rep` captures, logs, and summaries. Regenerate an SQLite export from a capture with `nsys export --type sqlite capture.nsys-rep`.

## Limitations

The implementations use synthetic inputs, a linear gap penalty, and integer scores. They report the best endpoint and checksum. Traceback, affine gaps, and file-based sequence input are outside the current interface. Timing data comes from one laptop and a single-node MPI run. Startup overhead, tile and block sizes, and thread scheduling affect the comparisons.
