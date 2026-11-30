# Team 16 (Cluster D, Problem 16) — Experiment & Development Log

## Hardware & Toolchain Environment
- **CPU**: AMD Ryzen 7 4800H (8 cores, 16 threads, L1d 256 KiB, L1i 256 KiB, L2 4 MiB, L3 8 MiB, AVX2/FMA)
- **RAM**: 15 GiB
- **GPU**: NVIDIA GeForce RTX 3050 Laptop GPU (16 SMs, 2048 CUDA cores, 1.500 GHz boost, 3768 MiB GDDR6, 128-bit bus, SM 8.6)
- **Compilers / Libraries**: `g++`/`gcc` (`-O3 -march=native -ffast-math`), Open MPI 4.1.6 (`mpicxx`), CUDA 12.0 (`nvcc -arch=sm_86`), Python 3 (`numpy`, `matplotlib`, `Pillow`).

## Log Entries
- **Setup & Architecture**:
  - Created standard brief directory structure inside `team16/` (`src/`, `scripts/`, `results/raw/`, `results/plots/`, `report/`, `LOG.md`).
  - Implemented `stream_bench.c`, `gpu_info.cu`, `pipeline_seq.cpp` (`-O3 -fno-tree-vectorize`), `pipeline_cpu_p13.cpp` (OpenMP + AVX2/FMA separable Gaussian + Sobel + Threshold), `pipeline_mpi_p14.cpp` (2D Cartesian topology + `MPI_Type_vector` + non-blocking halo overlap + `MPI_Scatterv`/`MPI_Gatherv`), and `pipeline_gpu_p15.cu` (constant-memory + shared-memory tiled separable Gaussian/Sobel/Threshold in `staged`, `resident`, and `streams` modes).
  - Verified bit-exact / 0-error match (`final_max_diff = 0`, `thresh_mismatch_pct = 0.0000%`) across all CPU, MPI, and GPU implementations against the sequential baseline on `img_1MP.pgm`.
- **Observations**:
  - CPU RAPL sysfs (`/sys/class/powercap/intel-rapl:0/energy_uj`) and `perf stat -e power/energy-pkg/` require `perf_event_paranoid <= 0` / read permissions on `/sys/class/powercap/` before final CPU/MPI energy numbers can be captured.
  - GPU `nvidia-smi` power polling works out of the box without elevated privileges.
