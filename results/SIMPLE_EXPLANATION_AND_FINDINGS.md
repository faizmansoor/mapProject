# Problem 16 Explained Simply: What We Did, What We Found, and How It Solves the Brief

**Team 16 (Cluster D):** Faiz Mansoor, Basavesh, Abhijit Gautam  
**System Tested:** AMD Ryzen 7 4800H (8 cores / 16 threads) + NVIDIA GeForce RTX 3050 Laptop GPU

---

## 1. What the Problem Is Really About (In Plain English)

### Why Single-Step Benchmarks Can Mislead You
Most programming assignments test **one** operation by itself — for example, "blur one image as fast as possible." On a single heavy calculation, a GPU usually crushes a CPU because a GPU has thousands of tiny math cores (our RTX 3050 has **2,048 CUDA cores**) compared to a CPU's handful of big cores (our Ryzen 7 has **8 cores**).

**Real apps don't just run one step.** A real camera or vision app runs an **assembly line** of steps one after another:
1. **Smooth the photo** (Gaussian blur) to remove grain/noise.
2. **Detect edges** (Sobel) to find outlines of objects.
3. **Threshold** to turn those edges into a clean black-and-white mask.

### The Hidden Trap: Moving Data Back and Forth
Imagine two workshops across the street from each other:
- **CPU Workshop:** Slower at doing 1,000 math problems at once, **but** the image is already sitting right on its workbench (main RAM / CPU cache).
- **GPU Workshop:** Super fast at doing 1,000 math problems at once, **but** to work on an image, a truck (the **PCIe bus**) has to pack up the image from CPU RAM, drive it to GPU memory (VRAM), wait for the GPU, and drive it back.

If you run a 3-step pipeline **naively** on a GPU — blur on GPU, truck it back to CPU, truck it back to GPU for Sobel, truck it back to CPU, truck it back to GPU for threshold, truck it back — **you spend almost all your time loading and unloading trucks instead of doing math.** That is what *"A GPU can lose its advantage if data transfers dominate"* means.

### Two Other Real-World Questions This Project Asks
1. **At what image size does the GPU actually start winning?**  
   For tiny images (like 250×250 pixels), driving the truck to the GPU takes longer than the CPU just finishing the whole job inside its super-fast on-chip cache (`8 MB` L3). Only once the image gets big enough does the GPU's massive parallel speed pay off for the trip.
2. **Is the fastest way also the greenest (most energy-efficient) way?**  
   Speed is measured in **Images per second**. Energy efficiency is measured in **Images per Joule** ($\text{Energy in Joules} = \text{Power in Watts} \times \text{Time in seconds}$). Even if a chip uses more Watts while working hard, if it finishes 20× or 75× faster, it can burn **much less total electricity per image**.

---

## 2. What We Did (Step by Step)

### A. Built the 3-Step Pipeline
We implemented the exact same 3-stage pipeline across every platform so all results are apples-to-apples and verified against the sequential baseline (**0 pixel error**, `0.0000%` mismatch):
1. **7×7 Separable Gaussian Blur** (`σ = 1.0`, nearest-edge border clamping)
2. **3×3 Sobel Edge Magnitude** ($\sqrt{G_x^2 + G_y^2}$, clamped to `0–255`)
3. **Binary Threshold** (values `>= 128` become `255`, others `0`)

### B. Built All Required Platform Versions (`team16/src/`)
Because Team 13 only had separate Gaussian and partial-Sobel filters, Team 14's MPI folder implemented a box filter, and Team 15's CUDA code was not present, we built unified end-to-end versions using each team's best techniques:
- **Sequential Baseline (`pipeline_seq.cpp`, `-O3`):** Plain 1-core CPU reference used to check accuracy and measure speedup.
- **Best CPU — P13 Style (`pipeline_cpu_p13.cpp`):** Uses OpenMP across cores, splits 2D Gaussian into two 1D passes, initializes memory in parallel (NUMA first-touch), and uses **AVX2/FMA** (processes 8 pixels in a single CPU instruction).
- **Best MPI — P14 Style (`pipeline_mpi_p14.cpp`):** Splits the image into a 2D grid across MPI processes (`MPI_Cart_create`), swaps border strips/columns ("halos") using non-blocking `MPI_Isend`/`MPI_Irecv` while computing the interior, and distributes/collects with `MPI_Scatterv`/`MPI_Gatherv`.
- **GPU — P15 + P16 (`pipeline_gpu_p15.cu`):** Stores filter weights in fast GPU constant memory and image tiles in on-chip shared memory, tested in **three** transfer modes:
  1. **`staged`:** Copies image CPU ↔ GPU before and after *every* stage (6 PCIe transfers total).
  2. **`resident`:** Copies image to GPU **once**, keeps intermediate results on the GPU between all 3 stages, and copies the final answer back **once** (2 PCIe transfers total).
  3. **`streams`:** Splits the image into horizontal strips across 4 CUDA streams so copying and GPU math happen **at the same time**.

### C. Measured Hardware, Speed, Power, and Sizes
- **Hardware & Memory Bandwidth:** Measured CPU RAM speed with **STREAM** (`17.45 GB/s` Triad) and GPU VRAM speed (`182.48 GB/s`, `6144 GFLOP/s` FP32 peak) to build the **Roofline model**.
- **8 Image Sizes Tested:** From tiny `0.0625 MP` (250×250) and `0.25 MP`, `0.5 MP`, up to all five Cluster D sizes: `1 MP`, `4 MP`, `16 MP`, `36 MP`, and `100 MP` (`10000×10000`).
- **Repetitions:** Ignored 3 warm-up runs and averaged **10 timed runs** (reporting mean ± standard deviation with error bars on charts).
- **Power Measurement:** Used Linux **RAPL** (`/sys/class/powercap/intel-rapl:0/energy_uj`) for CPU/MPI Watts and **`nvidia-smi`** for GPU Watts, then computed **Joules per image** and **Images per Joule**.

---

## 3. What We Found Out (Key Findings)

### Finding 1: Copying Data Between Steps Ruins GPU Speed (`staged` vs. `resident` vs. `streams`)
On a huge **100 MP** (`10000×10000`) image:

| Implementation | Total Time | Compute Time | Transfer / Comm Time | Speed (Images/s) | Speedup vs. Seq |
|---|---:|---:|---:|---:|---:|
| Sequential (`-O3`, 1 core) | `2201.35 ms` | `2201.35 ms` | `0.00 ms` | `0.45 img/s` | `1.00×` |
| Best CPU (8 cores + AVX2) | `105.45 ms` | `105.45 ms` | `0.00 ms` | `9.48 img/s` | `20.88×` |
| Best MPI (8 ranks, 1 node) | `305.25 ms` | `208.09 ms` | `98.12 ms` | `3.28 img/s` | `7.21×` |
| **GPU Staged** (6 transfers) | `109.77 ms` | `20.28 ms` | **`89.43 ms` (81%!)** | `9.11 img/s` | `20.05×` |
| **GPU Resident** (2 transfers) | `50.38 ms` | `20.60 ms` | `29.78 ms` | `19.85 img/s` | `43.69×` |
| **GPU Streams** (overlapped) | **`28.17 ms`** | `28.17 ms` | *(hidden)* | **`35.50 img/s`** | **`78.16×`** |

- **`gpu_p15_staged` actually lost to the 8-core CPU** (`109.77 ms` vs `105.45 ms`) because `89.43 ms` was wasted copying data back and forth across PCIe!
- Keeping the image on the GPU (`gpu_p15_resident`) cut runtime in half (`50.38 ms`).
- Overlapping copies and math with CUDA streams (`gpu_p15_streams`) cut runtime to **`28.17 ms`** (**3.74× faster than the best CPU**).

### Finding 2: Where the GPU Starts Beating the CPU (Break-Even Size)
- At **`0.0625 MP`** (250×250 pixels), the image fits completely in the CPU's 8 MB L3 cache. The 8-core CPU finishes in **`0.05 ms`**, beating GPU Resident (`0.06 ms`), GPU Streams (`0.11 ms`), and GPU Staged (`0.16 ms`).
- Once image size passes **`~0.165 MP`** (roughly 406×406 pixels) for **`gpu_p15_resident`** and **`~0.172 MP`** for **`gpu_p15_streams`**, the GPU beats the CPU and stays faster for every larger image up to 100 MP.
- **`gpu_p15_staged` never consistently beats the 8-core CPU** at any tested size up to 100 MP.

### Finding 3: Faster Means Much Less Energy Per Image
On a **100 MP** image:
- **Sequential CPU** runs at `23.84 W` for `2.20 seconds` = **`52.48 Joules/image`** (`0.02 images/Joule`).
- **Best CPU (8 cores)** runs at `37.70 W` for `0.105 seconds` = **`3.98 Joules/image`** (`0.25 images/Joule`).
- **MPI (8 ranks)** runs at `41.10 W` for `0.305 seconds` = **`12.55 Joules/image`** (`0.08 images/Joule`).
- **GPU Staged** runs at `25.77 W` for `0.110 seconds` = **`2.83 Joules/image`** (`0.35 images/Joule`).
- **GPU Resident** runs at `21.41 W` for `0.050 seconds` = **`1.08 Joules/image`** (`0.93 images/Joule`).
- **GPU Streams** runs at `18.77 W` for `0.028 seconds` = **`0.53 Joules/image`** (**`1.89 images/Joule`**).

Finishing quickly slashes total energy: **GPU Streams uses ~7.5× less energy per image than the optimized 8-core CPU**, and **~95× less energy than the sequential baseline**.

### Finding 4: Why Single-Node MPI Was Slower Than OpenMP CPU
On one laptop, `mpi_p14_2d_overlap` (8 ranks) ran in `305.25 ms` at 100 MP vs. OpenMP CPU's `105.45 ms`. That is because OpenMP threads share RAM directly without copying, while MPI has to pack 2D tiles, call `MPI_Scatterv`/`MPI_Gatherv`, and exchange halo borders (`98.12 ms` in communication/transfer overhead). MPI's strength is scaling across **multiple machines**, not beating shared-memory OpenMP on a single laptop.

---

## 4. How Each Project Requirement Was Solved (Quick Map)

| Problem 16 Requirement | How We Solved It | File to Open |
|---|---|---|
| 1. Build Gaussian → Sobel → Threshold pipeline | Implemented identically across all platforms; verified `0` pixel difference | `team16/src/common.h`, `pipeline_seq.cpp` |
| 2. Run on best CPU (P13), MPI (P14), GPU (P15), plus Device-Resident GPU | Built `cpu_p13_omp_avx2`, `mpi_p14_2d_overlap`, and `gpu_p15` (`staged`, `resident`, `streams`) | `team16/src/pipeline_*.cpp` & `.cu` |
| 3. Measure CPU RAPL & GPU `nvidia-smi` power; compute Joules | Automated RAPL sysfs + `nvidia-smi` power sampling and `J/image`, `Images/J` math | `team16/scripts/power_monitor.py`, `analyze_results.py` |
| 4. Find GPU-vs-CPU break-even image size (with transfers) | Swept `0.0625 MP`–`100 MP`, interpolated crossover (`~0.165 MP` resident, `~0.172 MP` streams) | `team16/results/plots/breakeven_gpu_vs_cpu.png` |
| 5. Introduction, comparison & discussion + standard graphs | Wrote complete report text, tables, Roofline, error-bar charts, and mergeable CSV | `team16/report/team16_final_report.md`, `team16/results/plots/*.png` |
