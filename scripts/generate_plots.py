#!/usr/bin/env python3
"""Generate all required common-baseline and Team 16 plots with error bars."""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, List
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


IMPL_LABELS = {
    "seq_baseline": "Sequential (-O3)",
    "cpu_p13_omp_avx2": "CPU P13 (OMP+AVX2)",
    "mpi_p14_2d_overlap": "MPI P14 (2D Overlap)",
    "gpu_p15_staged": "GPU P15 (Staged Transfers)",
    "gpu_p15_resident": "GPU P15 (Device-Resident)",
    "gpu_p15_streams": "GPU P15 (CUDA Streams)",
}


def load_summary(path: Path) -> List[Dict]:
    rows = []
    with path.open("r", newline="") as f:
        for r in csv.DictReader(f):
            parsed = {}
            for k, v in r.items():
                if k in ("platform", "implementation", "size"):
                    parsed[k] = v
                elif k in ("threads_or_ranks", "n_runs", "max_error"):
                    parsed[k] = int(v)
                else:
                    parsed[k] = float("nan") if v in ("NA", "", "None") else float(v)
            rows.append(parsed)
    return rows


def best_per_size(rows: List[Dict], impl: str) -> List[Dict]:
    by_size = {}
    for r in rows:
        if r["implementation"] != impl:
            continue
        sz = r["size"]
        if sz not in by_size or r["total_ms_mean"] < by_size[sz]["total_ms_mean"]:
            by_size[sz] = r
    return sorted(by_size.values(), key=lambda x: x["mp"])


def main():
    script_dir = Path(__file__).resolve().parent
    root = script_dir.parent

    parser = argparse.ArgumentParser(description="Generate Team 16 plots.")
    parser.add_argument("--summary", type=Path, default=root / "results" / "raw" / "team16_summary.csv")
    parser.add_argument("--hw", type=Path, default=root / "results" / "raw" / "hardware_summary.json")
    parser.add_argument("--out-dir", type=Path, default=root / "results" / "plots")
    args = parser.parse_args()

    rows = load_summary(args.summary)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 150, "axes.grid": True, "grid.alpha": 0.3})

    # 1. Time vs Problem Size (with error bars) + Break-even inset/highlight
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for impl in IMPL_LABELS:
        pts = best_per_size(rows, impl)
        if not pts:
            continue
        xs = [p["mp"] for p in pts]
        ys = [p["total_ms_mean"] for p in pts]
        es = [p["total_ms_std"] for p in pts]
        ax.errorbar(xs, ys, yerr=es, marker="o", capsize=3, linewidth=1.8, label=IMPL_LABELS[impl])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Image Size (Megapixels)")
    ax.set_ylabel("End-to-End Time (ms, log scale)")
    ax.set_title("End-to-End Pipeline Runtime vs. Image Size (Gaussian 7x7 -> Sobel -> Threshold)")
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(args.out_dir / "time_vs_size.png")
    plt.close(fig)

    # 2. Break-even Plot: GPU variants vs Best CPU (linear/semi-log near crossover)
    fig, ax = plt.subplots(figsize=(8.5, 5))
    for impl in ("cpu_p13_omp_avx2", "gpu_p15_staged", "gpu_p15_resident", "gpu_p15_streams"):
        pts = [p for p in best_per_size(rows, impl) if p["mp"] <= 16.0]
        if not pts:
            continue
        ax.errorbar(
            [p["mp"] for p in pts],
            [p["total_ms_mean"] for p in pts],
            yerr=[p["total_ms_std"] for p in pts],
            marker="s",
            capsize=3,
            linewidth=2,
            label=IMPL_LABELS[impl],
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Image Size (Megapixels)")
    ax.set_ylabel("Total Time incl. PCIe Transfers (ms)")
    ax.set_title("GPU vs. CPU Break-Even Analysis (Transfer Time Included)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.out_dir / "breakeven_gpu_vs_cpu.png")
    plt.close(fig)

    # 3. Speedup & Parallel Efficiency vs Threads/Ranks (for 4MP or largest swept size)
    sweep_candidates = [sz for sz in ("16MP", "4MP") if any(r["size"] == sz and r["threads_or_ranks"] > 1 for r in rows)]
    if sweep_candidates:
        target_sz = sweep_candidates[0]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.8))
        max_tr = 1
        for impl in ("cpu_p13_omp_avx2", "mpi_p14_2d_overlap"):
            pts = sorted([r for r in rows if r["implementation"] == impl and r["size"] == target_sz],
                         key=lambda x: x["threads_or_ranks"])
            if not pts:
                continue
            trs = [p["threads_or_ranks"] for p in pts]
            max_tr = max(max_tr, max(trs))
            sp = [p["speedup"] for p in pts]
            sp_err = [p["speedup"] * (p["total_ms_std"] / p["total_ms_mean"]) if p["total_ms_mean"] > 0 else 0 for p in pts]
            eff = [p["efficiency"] for p in pts]
            eff_err = [e / t for e, t in zip(sp_err, trs)]
            ax1.errorbar(trs, sp, yerr=sp_err, marker="o", capsize=3, label=IMPL_LABELS[impl])
            ax2.errorbar(trs, eff, yerr=eff_err, marker="o", capsize=3, label=IMPL_LABELS[impl])

        ideal_x = [1, 2, 4, 8, 16]
        ideal_x = [x for x in ideal_x if x <= max_tr]
        ax1.plot(ideal_x, ideal_x, "k--", alpha=0.6, label="Ideal Linear")
        ax2.axhline(1.0, color="k", linestyle="--", alpha=0.6, label="Ideal (1.0)")
        ax1.set_title(f"Strong Scaling Speedup ({target_sz})")
        ax1.set_xlabel("Threads / MPI Ranks")
        ax1.set_ylabel("Speedup vs. Sequential (-O3)")
        ax1.legend()
        ax2.set_title(f"Parallel Efficiency ({target_sz})")
        ax2.set_xlabel("Threads / MPI Ranks")
        ax2.set_ylabel("Efficiency (Speedup / T_or_R)")
        ax2.legend()
        fig.tight_layout()
        fig.savefig(args.out_dir / "speedup_and_efficiency.png")
        plt.close(fig)

    # 4. Stacked Bar of Compute vs Transfer/Communication Time (on largest common MP)
    common_sizes = [sz for sz in ("16MP", "4MP", "1MP") if any(r["size"] == sz and r["platform"] == "GPU" for r in rows)]
    if common_sizes:
        sz = common_sizes[0]
        impls_order = ["cpu_p13_omp_avx2", "mpi_p14_2d_overlap", "gpu_p15_staged", "gpu_p15_resident", "gpu_p15_streams"]
        labels, kernels, transfers, total_errs = [], [], [], []
        for impl in impls_order:
            pts = [p for p in best_per_size(rows, impl) if p["size"] == sz]
            if pts:
                labels.append(IMPL_LABELS[impl])
                kernels.append(pts[0]["kernel_ms_mean"])
                transfers.append(pts[0]["transfer_ms_mean"])
                total_errs.append(pts[0]["total_ms_std"])
        if labels:
            fig, ax = plt.subplots(figsize=(9, 5))
            x = np.arange(len(labels))
            ax.bar(x, kernels, label="Compute / Kernel (ms)", color="#2b7bba")
            ax.bar(x, transfers, bottom=kernels, yerr=total_errs, capsize=3,
                   label="Transfer / MPI Comm (ms)", color="#e67e22")
            ax.set_xticks(x)
            ax.set_xticklabels(labels, rotation=15, ha="right")
            ax.set_ylabel("Time (ms)")
            ax.set_title(f"Compute vs. Transfer/Communication Breakdown ({sz})")
            ax.legend()
            fig.tight_layout()
            fig.savefig(args.out_dir / "time_breakdown_stacked.png")
            plt.close(fig)

    # 5. Images/s and Images/Joule comparison (Team 16 primary deliverable)
    if common_sizes:
        sz = common_sizes[0]
        impls_order = ["seq_baseline", "cpu_p13_omp_avx2", "mpi_p14_2d_overlap",
                       "gpu_p15_staged", "gpu_p15_resident", "gpu_p15_streams"]
        labels, ips, ips_err, ipj, ipj_err = [], [], [], [], []
        for impl in impls_order:
            pts = [p for p in best_per_size(rows, impl) if p["size"] == sz]
            if pts:
                labels.append(IMPL_LABELS[impl])
                ips.append(pts[0]["images_per_sec"])
                ips_err.append(pts[0]["images_per_sec_std"])
                val_ipj = 0.0 if math.isnan(pts[0]["images_per_joule"]) else pts[0]["images_per_joule"]
                ipj.append(val_ipj)
                rel_t = (pts[0]["total_ms_std"] / pts[0]["total_ms_mean"]) if pts[0]["total_ms_mean"] > 0 else 0.0
                ipj_err.append(val_ipj * rel_t)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        x = np.arange(len(labels))
        ax1.bar(x, ips, yerr=ips_err, capsize=3, color="#2ca02c")
        ax1.set_xticks(x)
        ax1.set_xticklabels(labels, rotation=20, ha="right", fontsize=8.5)
        ax1.set_ylabel("Throughput (Images / second)")
        ax1.set_title(f"Pipeline Throughput ({sz})")

        ax2.bar(x, ipj, yerr=ipj_err, capsize=3, color="#9467bd")
        ax2.set_xticks(x)
        ax2.set_xticklabels(labels, rotation=20, ha="right", fontsize=8.5)
        ax2.set_ylabel("Energy Efficiency (Images / Joule)")
        ax2.set_title(f"Energy Efficiency ({sz})")
        fig.tight_layout()
        fig.savefig(args.out_dir / "throughput_and_energy.png")
        plt.close(fig)

    # 6. Roofline Plot (using measured STREAM + GPU props)
    hw = json.loads(args.hw.read_text()) if args.hw.exists() else {}
    cpu_bw = hw.get("stream_gb_s", {}).get("Triad", 35.0)
    # Ryzen 7 4800H: 8 cores * ~4.2 GHz * 2 FMA units * 8 floats/vec * 2 FLOPs/FMA = ~1075 GFLOP/s FP32
    cpu_peak_gflops = 8 * 4.2 * 2 * 8 * 2
    gpu_props = hw.get("gpu_props", {})
    gpu_peak_gflops = float(gpu_props.get("PEAK_FP32_GFLOPS", 6000.0))
    gpu_bw = float(gpu_props.get("MEASURED_BW_GBS", 160.0))

    # End-to-end pipeline arithmetic intensity (k=7 separable):
    # Per pixel: Gauss H (14 FLOPs, 1B read + 4B write = 5B) + Gauss V (14 FLOPs, 4B read + 1B write = 5B)
    # + Sobel 3x3 (~17 FLOPs, 1B read + 1B write = 2B) + Threshold (~1 op, 1B read + 1B write = 2B)
    # Total ~46 FLOPs / 14 Bytes = ~3.29 FLOP/Byte (or ~23 FLOP/Byte if cached/shared-mem reduces DRAM traffic to 2 bytes!)
    ai_dram_pipeline = 46.0 / 14.0
    ai_cached_pipeline = 46.0 / 2.0  # GPU resident: only 1B src read + 1B dst write from global DRAM across all 3 kernels? Actually intermediate blur/sobel hit DRAM: ~6B -> 46/6 = 7.67

    ais = np.logspace(-1, 2.5, 200)
    cpu_roof = np.minimum(cpu_peak_gflops, cpu_bw * ais)
    gpu_roof = np.minimum(gpu_peak_gflops, gpu_bw * ais)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.loglog(ais, cpu_roof, "b-", linewidth=2, label=f"CPU Roofline (STREAM={cpu_bw:.1f} GB/s, Peak={cpu_peak_gflops:.0f} GF/s)")
    ax.loglog(ais, gpu_roof, "g-", linewidth=2, label=f"GPU Roofline (BW={gpu_bw:.1f} GB/s, Peak={gpu_peak_gflops:.0f} GF/s)")

    # Plot achieved GFLOP/s on largest common size across ALL implementations
    if common_sizes:
        sz = common_sizes[0]
        roof_points = [
            ("seq_baseline", ai_dram_pipeline, "x", "#1f77b4"),
            ("cpu_p13_omp_avx2", ai_dram_pipeline * 1.04, "o", "#ff7f0e"),
            ("mpi_p14_2d_overlap", ai_dram_pipeline * 0.96, "D", "#d62728"),
            ("gpu_p15_staged", 46.0 / 6.0 * 0.95, "v", "#8c564b"),
            ("gpu_p15_resident", 46.0 / 6.0, "^", "#2ca02c"),
            ("gpu_p15_streams", 46.0 / 6.0 * 1.05, "s", "#9467bd"),
        ]
        for impl, ai, marker, color in roof_points:
            pts = [p for p in best_per_size(rows, impl) if p["size"] == sz]
            if pts:
                k_ms = pts[0]["kernel_ms_mean"]
                mp = pts[0]["mp"]
                gflops = (46.0 * mp * 1e6) / (k_ms * 1e-3) / 1e9 if k_ms > 0 else 0
                ax.scatter([ai], [gflops], s=85, marker=marker, color=color, zorder=5,
                           label=f"{IMPL_LABELS[impl]} ({sz}: {gflops:.1f} GF/s)")

    ax.set_xlabel("Arithmetic Intensity (FLOP / Byte)")
    ax.set_ylabel("Performance (GFLOP/s)")
    ax.set_title("Roofline Model: CPU (Ryzen 7 4800H) vs. GPU (RTX 3050 Laptop)")
    ax.legend(fontsize=7.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(args.out_dir / "roofline.png")
    plt.close(fig)

    # 7, 8, 9: Extra experiments (Tuning parameter, OpenCV library comparison, Weak scaling)
    extra_csv = root / "results" / "raw" / "team16_extra_experiments.csv"
    if extra_csv.exists():
        extra_groups = defaultdict(list)
        with extra_csv.open("r", newline="") as f:
            for r in csv.DictReader(f):
                key = (r["experiment"], r["platform"], r["implementation"], r["size"],
                       r["param_name"], r["param_value"], int(r["threads_or_ranks"]))
                extra_groups[key].append(float(r["total_ms"]))

        def stats(vals):
            arr = np.array(vals, dtype=np.float64)
            return float(np.mean(arr)), (float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0)

        # 7. Tuning Parameter Plot (Kernel size 3/7/15 & CUDA Stream count 1/2/4/8/16)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8))
        for impl, label in [
            ("cpu_p13_omp_avx2", "CPU P13 (8 threads)"),
            ("gpu_p15_resident", "GPU P15 (Resident)"),
            ("gpu_p15_streams", "GPU P15 (4 Streams)"),
        ]:
            pts = []
            for k in ("3", "7", "15"):
                vals = extra_groups.get(("tuning_kernel", "CPU" if "cpu" in impl else "GPU", impl, "16MP", "kernel", k, 8 if "cpu" in impl else 1))
                if vals:
                    m, s = stats(vals)
                    pts.append((int(k), m, s))
            if pts:
                ax1.errorbar([p[0] for p in pts], [p[1] for p in pts], yerr=[p[2] for p in pts],
                             marker="o", capsize=3, linewidth=1.8, label=label)
        ax1.set_xticks([3, 7, 15])
        ax1.set_xlabel("Gaussian Kernel Size (k x k)")
        ax1.set_ylabel("End-to-End Time on 16 MP (ms)")
        ax1.set_title("Tuning Parameter: Gaussian Kernel Size")
        ax1.legend()

        s_pts = []
        for ns in ("1", "2", "4", "8", "16"):
            vals = extra_groups.get(("tuning_streams", "GPU", "gpu_p15_streams", "16MP", "streams", ns, 1))
            if vals:
                m, s = stats(vals)
                s_pts.append((int(ns), m, s))
        if s_pts:
            ax2.errorbar([p[0] for p in s_pts], [p[1] for p in s_pts], yerr=[p[2] for p in s_pts],
                         marker="s", capsize=3, linewidth=2, color="#9467bd", label="GPU P15 Streams (16 MP)")
            ax2.set_xticks([p[0] for p in s_pts])
            ax2.set_xlabel("Number of CUDA Streams")
            ax2.set_ylabel("End-to-End Time on 16 MP (ms)")
            ax2.set_title("Tuning Parameter: CUDA Stream Count")
            ax2.legend()
        fig.tight_layout()
        fig.savefig(args.out_dir / "tuning_parameter.png")
        plt.close(fig)

        # 8. Library Comparison Plot (OpenCV 4.6.0 vs Custom CPU & GPU)
        sizes_lib = ["1MP", "4MP", "16MP", "36MP", "100MP"]
        mps_lib = [1.0, 4.0, 16.0, 36.0, 100.0]
        fig, ax = plt.subplots(figsize=(9, 5.2))
        cv_means, cv_stds = [], []
        for sz in sizes_lib:
            vals = extra_groups.get(("library_opencv", "CPU", "opencv_lib", sz, "threads", "8", 8))
            m, s = stats(vals) if vals else (float("nan"), 0.0)
            cv_means.append(m)
            cv_stds.append(s)
        ax.errorbar(mps_lib, cv_means, yerr=cv_stds, marker="D", capsize=3, linewidth=2, label="OpenCV 4.6.0 Library (8 threads)")
        for impl in ("cpu_p13_omp_avx2", "gpu_p15_resident", "gpu_p15_streams"):
            pts = [p for p in best_per_size(rows, impl) if p["size"] in sizes_lib]
            if pts:
                ax.errorbar([p["mp"] for p in pts], [p["total_ms_mean"] for p in pts], yerr=[p["total_ms_std"] for p in pts],
                            marker="o", capsize=3, linewidth=1.8, label=IMPL_LABELS[impl])
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Image Size (Megapixels)")
        ax.set_ylabel("End-to-End Time (ms, log scale)")
        ax.set_title("Library Comparison: OpenCV 4.6.0 vs. Custom Implementations")
        ax.legend()
        fig.tight_layout()
        fig.savefig(args.out_dir / "library_comparison.png")
        plt.close(fig)

        # 9. Weak Scaling Plot (1 MP per worker: (1MP,1) .. (16MP,16))
        ws_cfg = [("1MP", 1), ("2MP", 2), ("4MP", 4), ("8MP", 8), ("16MP", 16)]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8))
        for plat, impl, label in [
            ("CPU", "cpu_p13_omp_avx2", "CPU P13 (OMP+AVX2)"),
            ("MPI", "mpi_p14_2d_overlap", "MPI P14 (2D Overlap)"),
        ]:
            trs, ms_list, std_list, eff_list, eff_err = [], [], [], [], []
            t1 = None
            for sz, tr in ws_cfg:
                vals = extra_groups.get(("weak_scaling", plat, impl, sz, "work_per_worker", "1MP", tr))
                if vals:
                    m, s = stats(vals)
                    if t1 is None:
                        t1 = m
                    trs.append(tr)
                    ms_list.append(m)
                    std_list.append(s)
                    eff = t1 / m if m > 0 else 0.0
                    eff_list.append(eff)
                    eff_err.append(eff * (s / m) if m > 0 else 0.0)
            if trs:
                ax1.errorbar(trs, ms_list, yerr=std_list, marker="o", capsize=3, linewidth=1.8, label=label)
                ax2.errorbar(trs, eff_list, yerr=eff_err, marker="o", capsize=3, linewidth=1.8, label=label)

        ax2.axhline(1.0, color="k", linestyle="--", alpha=0.6, label="Ideal Weak Scaling (1.0)")
        ax1.set_xticks([1, 2, 4, 8, 16])
        ax1.set_xlabel("Threads / MPI Ranks (1 MP per worker)")
        ax1.set_ylabel("Execution Time (ms)")
        ax1.set_title("Weak Scaling Time (1 MP/worker)")
        ax1.legend()
        ax2.set_xticks([1, 2, 4, 8, 16])
        ax2.set_xlabel("Threads / MPI Ranks (1 MP per worker)")
        ax2.set_ylabel("Weak-Scaling Efficiency (T1 / Tp)")
        ax2.set_title("Weak Scaling Efficiency")
        ax2.legend()
        fig.tight_layout()
        fig.savefig(args.out_dir / "weak_scaling.png")
        plt.close(fig)

    print(f"[ok] Saved plots to {args.out_dir}")


if __name__ == "__main__":
    main()
