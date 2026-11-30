# Team 16 (Cluster D — Problem 16): End-to-End Pipeline & Energy Study Guide

This document covers:
1. **Prerequisite Steps Before Running/Benchmarking** (system permissions, datasets, toolchains)
2. **Project Architecture** (Common Baseline + P13 CPU + P14 MPI + P15 GPU + P16 End-to-End)
3. **Step-by-Step Build, Verification, Benchmark, and Results Workflow**
4. **CSV Merge Schema & Results Calculation Formulas**

---

## 1. Steps to Complete Before Starting / Benchmarking

Before collecting final report numbers on Linux, complete these four setup checks:

### Step 1.1: Unlock CPU Power Measurement (RAPL & `perf`)
By default on Ubuntu/Linux, `kernel.perf_event_paranoid = 4` and `/sys/class/powercap/intel-rapl:0/energy_uj` is `0600` (root-only), which prevents `perf` and unprivileged scripts from reading CPU package energy.
Run these commands **once per boot** (or persist `kernel.perf_event_paranoid = -1` in `/etc/sysctl.conf`):

```bash
# Allow perf stat to read power/energy-pkg/ without root
sudo sysctl -w kernel.perf_event_paranoid=-1

# Allow direct microjoule-precision RAPL reads from sysfs
sudo chmod a+r /sys/class/powercap/intel-rapl*/energy_uj
sudo chmod a+r /sys/class/powercap/intel-rapl*/*/energy_uj

# Verify RAPL works cleanly:
perf stat -e power/energy-pkg/ -- sleep 0.2
cat /sys/class/powercap/intel-rapl:0/energy_uj
```

> **Note:** `nvidia-smi --query-gpu=power.draw --format=csv,noheader,nounits` works without `sudo`.

### Step 1.2: Verify Toolchains & Python Libraries
Ensure `g++`, `gcc`, `mpicxx` (Open MPI), `nvcc` (CUDA), and Python packages (`numpy`, `matplotlib`, `Pillow`) are present:

```bash
gcc --version
g++ --version
mpirun --version
nvcc --version
nvidia-smi
python3 -c "import numpy, matplotlib, PIL; print('All Python dependencies OK')"
```

### Step 1.3: Stabilize System State for Clean Benchmarks
- Plug in AC power (laptop CPU/GPU power limits and boost clocks throttle heavily on battery).
- Close heavy background apps (browsers, IDEs, video playback) so `total_ms` standard deviation stays low and RAPL doesn't include unrelated CPU load.
- Set CPU governor to `performance` if desired:
  ```bash
  sudo cpupower frequency-set -g performance 2>/dev/null || true
  ```

### Step 1.4: Generate Cluster D Datasets
Cluster D requires greyscale images of **1, 4, 16, 36, and 100 megapixels** upscaled from a real photo, plus sub-megapixel sizes (**0.0625, 0.25, 0.5 MP**) to pinpoint the exact GPU-vs-CPU transfer break-even point:

```bash
cd team16
python3 scripts/prepare_datasets.py --sizes 0.0625MP,0.25MP,0.5MP,1MP,4MP,16MP,36MP,100MP
```
This resizes `data/source_5.3.01.pgm` (self-contained inside `team16/data/`) using Lanczos resampling into `team16/data/img_<SIZE>.pgm`.

---

## 2. System & Code Architecture

### Repository Layout (`team16/`)
```text
team16/
├── .gitignore                     # Ignores bin/, __pycache__/, and large generated data/img_*.pgm
├── LOG.md                         # Hardware & experiment log
├── Makefile                       # Compiles all 6 binaries into bin/
├── WORKFLOW_AND_GUIDE.md          # This guide
├── src/
│   ├── common.h                   # PGM I/O, 1D Gaussian weights, clamp helpers, reference pipeline, verification
│   ├── stream_bench.c             # OpenMP STREAM Copy/Scale/Add/Triad bandwidth benchmark
│   ├── gpu_info.cu                # CUDA device query + empirical VRAM D2D bandwidth benchmark
│   ├── pipeline_seq.cpp           # Common Baseline: -O3 sequential reference (Gaussian -> Sobel -> Threshold)
│   ├── pipeline_cpu_p13.cpp       # P13 CPU: OpenMP static + NUMA first-touch + AVX2/FMA separable pipeline
│   ├── pipeline_mpi_p14.cpp       # P14 MPI: 2D Cartesian topology + MPI_Type_vector + non-blocking halo overlap
│   └── pipeline_gpu_p15.cu        # P15 GPU: constant-mem + shared-mem tiled kernels (staged / resident / streams)
├── scripts/
│   ├── prepare_datasets.py        # Lanczos upscaling from data/source_5.3.01.pgm to 0.0625..100 MP PGM images
│   ├── power_monitor.py           # CPU RAPL (sysfs / perf) + GPU nvidia-smi power sampler
│   ├── run_benchmarks.py          # Automated warmup + N-run suite emitting 14-column mergeable CSV
│   ├── analyze_results.py         # Results calculator: mean/std, speedup, efficiency, img/s, img/J, break-even
│   └── generate_plots.py          # Generates error-bar plots + Roofline + stacked breakdown in results/plots/
├── data/
│   └── source_5.3.01.pgm          # Self-contained reference photo (generated img_*.pgm files are gitignored)
├── results/
│   ├── raw/                       # Raw CSVs, hardware_summary.json, stream_results.csv, team16_summary.csv
│   └── plots/                     # All generated PNG charts (with error bars)
└── report/
    ├── team16_final_report.md     # Complete report section (intro, setup, comparison, discussion)
    ├── results_summary.md         # Auto-generated summary table & break-even metrics
    └── SIMPLE_EXPLANATION_AND_FINDINGS.md  # Plain-English walkthrough of what we did and found
```

### End-to-End Pipeline Specification
Every implementation executes the identical 3-stage pipeline (`uint8_t` intermediates so stages mirror chaining standalone P13/P14/P15 kernels):
1. **Stage 1 — Separable Gaussian Blur (`k×k`, default `k=7`, `σ=1.0`, clamp-to-edge)**:
   - Horizontal 1D pass (`uint8_t -> float`) followed by vertical 1D pass (`float -> uint8_t` rounded & clamped `[0,255]`).
   - Reduces work per pixel from $k^2$ to $2k$ operations (e.g., $49 \to 14$ ops for $7\times7$).
2. **Stage 2 — 3×3 Sobel Edge Magnitude (`uint8_t -> uint8_t`)**:
   - Computes both $G_x$ and $G_y$ gradients with clamp-to-edge borders, then $\text{round}(\sqrt{G_x^2 + G_y^2})$ clamped to `[0, 255]`.
3. **Stage 3 — Binary Threshold (`uint8_t -> uint8_t`)**:
   - `dst[i] = (sobel[i] >= 128) ? 255 : 0`.

### Platform Designs
- **Sequential (`pipeline_seq.cpp`)**: `-O3 -fno-tree-vectorize` scalar baseline used as the speedup denominator and correctness reference.
- **CPU P13 (`pipeline_cpu_p13.cpp`)**:
  - Pre-allocates and initializes buffers in parallel (NUMA first-touch).
  - Horizontal & vertical Gaussian passes use **AVX2 + FMA (`__m256`)** (8 floats/instruction) with row-major unit-stride access on the vertical pass and `schedule(static)` OpenMP parallelism.
  - Sobel 3×3 and Threshold are likewise parallelized with OpenMP + AVX2.
- **MPI P14 (`pipeline_mpi_p14.cpp`)**:
  - `MPI_Dims_create` + `MPI_Cart_create` 2D grid (`dims[0] × dims[1]`).
  - Rank 0 packs 2D tiles and distributes via `MPI_Scatterv`, then collects results via `MPI_Gatherv`.
  - Gaussian horizontal pass uses `MPI_Type_vector` + `MPI_Isend`/`MPI_Irecv` overlapped with interior column filtering; vertical pass overlaps row halo exchange with interior row filtering; Sobel overlaps row and column halo exchanges with interior `(localH-2)×(localW-2)` filtering.
  - Reports `total_ms` (end-to-end incl. Scatterv/Gatherv), `kernel_ms` (compute), and `transfer_ms` (Scatterv + Gatherv + halo wait).
- **GPU P15 (`pipeline_gpu_p15.cu`)**:
  - 1D Gaussian weights stored in **constant memory** (`__constant__ float c_gauss[31]`).
  - `(32×8)` thread blocks load tiles + halos into **`__shared__` memory** with coalesced global loads.
  - Three modes for Team 16's transfer vs. compute study:
    1. `staged`: Separate H2D + kernel + D2H per stage (6 PCIe transfers total — shows why naive GPU chaining loses to CPU).
    2. `resident`: Single H2D at start, all 3 stages remain in GPU VRAM, single D2H at end (eliminates 4 intermediate PCIe transfers).
    3. `streams`: Pinned host memory (`cudaMallocHost`) + 4 CUDA streams chunking the image into horizontal strips with `(r+1)` overlap halos so H2D, kernels, and D2H execute concurrently.

---

## 3. Complete Workflow & Commands

### Step 3.1: Build Everything
```bash
cd team16
make clean && make -j8
```

### Step 3.2: Run Common Baseline Hardware & STREAM Checks
```bash
./bin/gpu_info
./bin/stream_bench
```

### Step 3.3: Verify Correctness of Every Implementation
```bash
./bin/pipeline_seq data/img_1MP.pgm --runs 2 --warmup 1
./bin/pipeline_cpu_p13 data/img_1MP.pgm --threads 8 --verify --runs 2 --warmup 1
mpirun --oversubscribe -np 4 ./bin/pipeline_mpi_p14 data/img_1MP.pgm --verify --runs 2 --warmup 1
./bin/pipeline_gpu_p15 data/img_1MP.pgm --mode staged --verify --runs 2 --warmup 1
./bin/pipeline_gpu_p15 data/img_1MP.pgm --mode resident --verify --runs 2 --warmup 1
./bin/pipeline_gpu_p15 data/img_1MP.pgm --mode streams --verify --runs 2 --warmup 1
```
Expected: `max_diff=0` and `thresh_mismatch_pct=0.0000%`.

### Step 3.4: Run Full Benchmark Suite (with Power Measurement)
For quick validation (up to 16 MP, 5 runs):
```bash
python3 scripts/run_benchmarks.py --sizes 0.0625MP,0.25MP,0.5MP,1MP,4MP,16MP --runs 5 --threads 1,2,4,8,16 --ranks 1,2,4,8,16
```
For full paper-ready dataset (all sizes including 36 MP & 100 MP, 10 runs after 3 ignored warm-up runs; uses 8 physical CPU cores on non-sweep sizes):
```bash
python3 scripts/run_benchmarks.py --sizes 0.0625MP,0.25MP,0.5MP,1MP,4MP,16MP,36MP,100MP --runs 10 --warmup 3 --threads 1,2,4,8,16 --ranks 1,2,4,8,16
```

### Step 3.5: Calculate Results & Generate All Plots
```bash
python3 scripts/analyze_results.py
python3 scripts/generate_plots.py
```

---

## 4. Results Calculation & CSV Schema

### Raw CSV Columns (`results/raw/team16_p16_results.csv`)
```text
cluster,problem,platform,implementation,dataset,size,threads_or_ranks,run_id,total_ms,kernel_ms,transfer_ms,throughput,error,power_w
```
- `throughput` is recorded in **MP/s** ($\text{Megapixels} / (\text{total\_ms} / 1000)$) to match Cluster D's merge specification.

### Derived Team 16 Metrics (`scripts/analyze_results.py` $\to$ `results/raw/team16_summary.csv`)
For each `(platform, implementation, size, threads_or_ranks)` across all non-warmup runs:
- **Mean & Std Dev**: $\mu = \frac{1}{N}\sum x_i$, $\sigma = \sqrt{\frac{1}{N-1}\sum (x_i - \mu)^2}$
- **Speedup**: $S = \frac{T_{\text{seq}}}{T_{\text{parallel}}}$
- **Parallel Efficiency**: $E = \frac{S}{P}$ where $P = \text{threads\_or\_ranks}$
- **Images per Second**: $\text{Img/s} = \frac{1000}{\mu_{\text{total\_ms}}}$
- **Energy per Image (Joules)**: $E_{\text{img}} = P_{\text{avg}} \times \frac{\mu_{\text{total\_ms}}}{1000}$
- **Images per Joule**: $\text{Img/J} = \frac{1}{E_{\text{img}}}$
- **GPU vs. CPU Break-Even Size**: Linearly interpolated image size (MP) where $T_{\text{GPU}}(S) \le T_{\text{CPU}}(S)$ (with PCIe transfer time counted) and remains faster across all larger tested sizes.
- **Generated Plots (`results/plots/`)**:
  - `time_vs_size.png`
  - `breakeven_gpu_vs_cpu.png`
  - `speedup_and_efficiency.png`
  - `time_breakdown_stacked.png`
  - `throughput_and_energy.png`
  - `roofline.png`
