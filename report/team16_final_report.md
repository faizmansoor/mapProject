# Cluster D — Problem 16: End-to-End Pipeline and Energy Study

**Team 16:** Faiz Mansoor, Basavesh, Abhijit Gautam

---

## 1. Introduction
Real-world image processing applications chain multiple stages rather than executing a single isolated kernel. In this study, we construct an end-to-end 8-bit greyscale pipeline consisting of:
1. **Separable $7\times7$ Gaussian blur** ($\sigma = 1.0$, clamp-to-edge borders),
2. **$3\times3$ Sobel edge magnitude** ($\sqrt{G_x^2 + G_y^2}$, clamped to $[0,255]$), and
3. **Binary thresholding** (threshold $= 128 \to \{0, 255\}$).

Following Cluster D's common inputs, we evaluate image sizes of **1, 4, 16, 36, and 100 megapixels** (upscaled via Lanczos resampling from `5.3.01.pgm`), plus **0.0625, 0.25, and 0.5 MP** to resolve the GPU-vs-CPU transfer break-even point. Every parallel implementation is verified to match the `-O3` sequential baseline with `max_diff = 0` (`0.0000%` threshold mismatch), and every configuration is measured across 10 runs after 3 ignored warm-up runs.

---

## 2. Common Baseline: Hardware, STREAM & Roofline
- **CPU**: AMD Ryzen 7 4800H (8 physical cores, 16 threads; L1d 256 KiB, L1i 256 KiB, L2 4 MiB, L3 8 MiB; AVX2 + FMA; 15 GiB RAM).
- **GPU**: NVIDIA GeForce RTX 3050 Laptop GPU (16 SMs, 2048 CUDA cores @ 1.500 GHz boost, 3768 MiB GDDR6, 128-bit bus, SM 8.6).
- **Compilers & Flags**: `g++`/`gcc` 13.3.0 (`-O3 -march=native -ffast-math`), Open MPI 4.1.6 (`mpicxx`), CUDA 12.0 (`nvcc -O3 -arch=sm_86`).
- **STREAM Memory Bandwidth** (`40M` elements, 305.18 MB/array):
  - Copy: `13.618 GB/s` | Scale: `14.201 GB/s` | Add: `17.223 GB/s` | **Triad: `17.452 GB/s`**
- **GPU Memory Bandwidth & Peak Compute** (`gpu_info`):
  - Theoretical FP32 Peak: `6144.00 GFLOP/s` | Theoretical DRAM BW: `192.03 GB/s` | **Measured D2D BW: `182.48 GB/s`**

---

## 3. Platform Comparison & Results

Because Team 13's original codebase only implemented standalone Gaussian and horizontal-only Sobel filters, Team 14's MPI codebase implemented a box filter, and Team 15's CUDA code was not present in the workspace, we implemented unified, verified end-to-end versions incorporating each problem's best optimizations:
- **CPU (P13-style, `cpu_p13_omp_avx2`)**: OpenMP static scheduling, NUMA first-touch allocation, separable 1D Gaussian, and AVX2+FMA vectorization.
- **MPI (P14-style, `mpi_p14_2d_overlap`)**: 2D Cartesian topology (`MPI_Cart_create`), `MPI_Type_vector` column halos, non-blocking `MPI_Isend`/`MPI_Irecv` overlapped with interior compute, and `MPI_Scatterv`/`MPI_Gatherv`.
- **GPU (P15-style + P16, `gpu_p15_*`)**: Constant-memory weights and shared-memory `(32×8)` tiles evaluated in three transfer architectures:
  - `gpu_p15_staged`: Separate H2D/D2H per stage (6 PCIe transfers).
  - `gpu_p15_resident`: Single H2D at start and single D2H at end, keeping intermediates in GPU VRAM.
  - `gpu_p15_streams`: Pinned host memory with 4 CUDA streams overlapping H2D, compute, and D2H across horizontal strips.

### Key Measured Results (100 MP, 10000×10000)

| Implementation | T/R | Total (ms) | Kernel (ms) | Transfer (ms) | Throughput (MP/s) | Images/s | Power (W) | Energy (J/img) | Images/J | Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `seq_baseline` (`-O3`) | 1 | 2201.35 ± 37.29 | 2201.35 | 0.00 | 45.44 | 0.45 | 23.84 | 52.48 | 0.02 | 1.00x |
| `cpu_p13_omp_avx2` | 8 | 105.45 ± 4.85 | 105.45 | 0.00 | 950.13 | 9.48 | 37.70 | 3.98 | 0.25 | 20.88x |
| `mpi_p14_2d_overlap` | 8 | 305.25 ± 11.50 | 208.09 | 98.12 | 328.02 | 3.28 | 41.10 | 12.55 | 0.08 | 7.21x |
| `gpu_p15_staged` | 1 | 109.77 ± 0.17 | 20.28 | 89.43 | 910.98 | 9.11 | 25.77 | 2.83 | 0.35 | 20.05x |
| `gpu_p15_resident` | 1 | 50.38 ± 0.17 | 20.60 | 29.78 | 1984.79 | 19.85 | 21.41 | 1.08 | 0.93 | 43.69x |
| `gpu_p15_streams` | 1 | 28.17 ± 0.89 | 28.17 | 0.00 | 3553.49 | 35.50 | 18.77 | 0.53 | 1.89 | 78.16x |

---

## 4. Discussion

1. **PCIe Transfer Bottleneck & Device Residency (`staged` vs. `resident` vs. `streams`)**:
   - In `gpu_p15_staged`, kernel execution at 100 MP takes only `20.28 ms`, but 6 PCIe transfers consume **`89.43 ms` (81.5% of total runtime)**. As a result, `gpu_p15_staged` (`109.77 ms`) fails to consistently beat the 8-core AVX2 CPU (`105.45 ms`) across any tested size up to 100 MP.
   - Keeping intermediate buffers in GPU VRAM (`gpu_p15_resident`) eliminates 4 of 6 transfers, cutting transfer time from `89.43 ms` to `29.78 ms` and reducing end-to-end latency to `50.38 ms` (**2.18× faster** than staged).
   - Overlapping H2D, compute, and D2H with 4 CUDA streams (`gpu_p15_streams`) hides PCIe transfer latency behind kernel execution, reaching **`28.17 ms` (`35.50 img/s`, `78.16×` speedup)** — **3.74× faster than the 8-core AVX2 CPU**.

2. **GPU vs. CPU Break-Even Image Size**:
   - At `0.0625 MP` (250×250), the image fits inside the CPU's 8 MiB L3 cache, so `cpu_p13_omp_avx2` (`0.05 ms`) outperforms `gpu_p15_resident` (`0.06 ms`) and `gpu_p15_streams` (`0.11 ms`).
   - Once data spills beyond CPU cache and amortizes GPU kernel launch + PCIe latency, **`gpu_p15_resident` overtakes the CPU at `~0.165 MP`**, and **`gpu_p15_streams` overtakes at `~0.172 MP`**.

3. **Energy Efficiency (Images per Joule)**:
   - Even though the multicore CPU and GPU operate in a comparable instantaneous power envelope (`18–45 W`), energy per image scales with $P \times t$. At 100 MP, `seq_baseline` consumes `52.48 J/img` (`0.02 img/J`), `cpu_p13_omp_avx2` consumes `3.98 J/img` (`0.25 img/J`), `gpu_p15_resident` consumes `1.08 J/img` (`0.93 img/J`), and `gpu_p15_streams` achieves **`0.53 J/img` (`1.89 img/J`)** — **7.5× more energy-efficient than the optimized multicore CPU** and **~95× more energy-efficient than sequential execution**.

4. **Single-Node MPI vs. Shared-Memory OpenMP**:
   - On a single shared-memory node, `mpi_p14_2d_overlap` (8 ranks) achieves `7.21×` speedup at 100 MP (`305.25 ms`), trailing `cpu_p13_omp_avx2` (`105.45 ms`) because MPI incurs explicit `Scatterv`/`Gatherv` packing and halo copy/wait overhead (`98.12 ms` at 100 MP) rather than zero-copy shared-memory L3/DRAM access.
