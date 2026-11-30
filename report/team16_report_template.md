# Cluster D — Problem 16: End-to-End Image Processing Pipeline and Energy Study

## 1. Introduction
Real-world computer vision and image processing applications rarely execute a single isolated kernel. Instead, they chain multiple stages—here a separable 2D Gaussian blur ($7\times7$), a $3\times3$ Sobel edge detector, and binary thresholding—and transfer data between memory spaces and compute devices. While GPUs achieve massive raw arithmetic throughput, PCIe host-to-device (H2D) and device-to-host (D2H) transfers can dominate end-to-end latency when each stage round-trips through host memory, causing a discrete GPU to lose both its speed and energy advantage over a well-optimized multicore AVX2 CPU.

This study evaluates the end-to-end pipeline across four paradigms:
1. **Sequential Baseline (`-O3`)**: Scalar reference implementation verifying numerical accuracy (`max_diff = 0`).
2. **Multicore CPU (Problem 13)**: OpenMP static scheduling, NUMA first-touch allocation, separable 1D Gaussian passes, and AVX2+FMA vectorization.
3. **Distributed-Memory MPI (Problem 14)**: 2D Cartesian block decomposition (`MPI_Cart_create`), derived column datatypes (`MPI_Type_vector`), non-blocking `MPI_Isend`/`MPI_Irecv` overlapped with interior filtering, and `MPI_Scatterv`/`MPI_Gatherv`.
4. **GPU CUDA (Problem 15 + Problem 16)**: Constant-memory weights and shared-memory tiled kernels compared across three transfer architectures:
   - **Staged (`gpu_p15_staged`)**: Separate H2D/D2H per pipeline stage (6 transfers).
   - **Device-Resident (`gpu_p15_resident`)**: Single H2D and single D2H with all intermediates kept in GPU VRAM.
   - **CUDA Streams (`gpu_p15_streams`)**: Pinned host memory and 4 concurrent CUDA streams overlapping H2D, compute, and D2H across horizontal image strips.

## 2. Experimental Setup & Common Baseline
*(Populate with exact measured hardware & STREAM numbers from `results/raw/hardware_summary.json` and `results/raw/stream_results.csv`.)*

## 3. Results & Analysis
*(See auto-generated summary table in `report/results_summary.md` and error-bar plots in `results/plots/`.)*

### Key Questions Answered
- **Break-Even Image Size**: At what megapixel size do `gpu_p15_resident` and `gpu_p15_streams` overtake `cpu_p13_omp_avx2` when PCIe transfer time is included?
- **Device Residency Benefit**: How much latency and transfer overhead are eliminated by keeping intermediate buffers in GPU VRAM (`staged` vs. `resident`) and overlapping transfers (`streams`)?
- **Energy Efficiency (Images/Joule)**: How do CPU package energy (RAPL) and GPU board energy (`nvidia-smi`) compare across image sizes?
- **Roofline & Bottlenecks**: Where does the end-to-end pipeline sit relative to STREAM bandwidth and peak FLOP/s on CPU and GPU?

## 4. Discussion & Conclusions
- **Transfer Bottleneck vs. Compute Intensity**: When staged naively via host memory, PCIe transfers account for the majority of GPU runtime, allowing an 8-core AVX2 CPU to outperform the GPU on small and medium images. Keeping intermediate buffers device-resident eliminates 4 of 6 PCIe transfers, and CUDA streams further hide remaining transfer latency behind kernel execution.
- **MPI Communication Overhead**: Single-node MPI incurs explicit `Scatterv`/`Gatherv` packing and halo exchange costs compared to shared-memory OpenMP, trading shared-memory zero-copy efficiency for multi-node scalability.
- **Energy-Performance Tradeoff**: Faster execution reduces static/idle energy integral ($E = P \times t$), so high-throughput device-resident GPU execution can yield superior Images/Joule on large images despite higher instantaneous wattage.
