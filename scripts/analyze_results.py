#!/usr/bin/env python3
"""Results Calculator for Team 16 (P16): computes stats, speedup, efficiency, Images/s, J/img, Images/J, and GPU/CPU break-even."""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np


SIZE_TO_MP = {
    "0.0625MP": 0.0625,
    "0.25MP": 0.25,
    "0.5MP": 0.499849,  # 707x707
    "1MP": 1.0,
    "2MP": 1.999396,    # 1414x1414
    "4MP": 4.0,
    "8MP": 7.997584,    # 2828x2828
    "16MP": 16.0,
    "36MP": 36.0,
    "100MP": 100.0,
}


def mean_std(vals: List[float]) -> Tuple[float, float]:
    arr = np.array(vals, dtype=np.float64)
    if len(arr) == 0:
        return 0.0, 0.0
    if len(arr) == 1:
        return float(arr[0]), 0.0
    return float(np.mean(arr)), float(np.std(arr, ddof=1))


def main():
    script_dir = Path(__file__).resolve().parent
    root = script_dir.parent

    parser = argparse.ArgumentParser(description="Analyze Team 16 raw CSV results.")
    parser.add_argument("--csv", type=Path, default=root / "results" / "raw" / "team16_p16_results.csv")
    parser.add_argument("--out-csv", type=Path, default=root / "results" / "raw" / "team16_summary.csv")
    parser.add_argument("--out-md", type=Path, default=root / "report" / "results_summary.md")
    args = parser.parse_args()

    if not args.csv.exists():
        raise FileNotFoundError(f"Raw CSV not found: {args.csv}")

    groups = defaultdict(list)
    with args.csv.open("r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            key = (row["platform"], row["implementation"], row["size"], int(row["threads_or_ranks"]))
            groups[key].append(row)

    # First pass: sequential mean times per size AND P=1 self-baseline times for Karp-Flatt
    seq_means: Dict[str, float] = {}
    self_p1_means: Dict[Tuple[str, str], float] = {}
    for (plat, impl, size, tr), rows in groups.items():
        m, _ = mean_std([float(r["total_ms"]) for r in rows])
        if impl == "seq_baseline":
            seq_means[size] = m
        if tr == 1:
            self_p1_means[(impl, size)] = m

    summary_rows = []
    for (plat, impl, size, tr), rows in sorted(
        groups.items(), key=lambda x: (SIZE_TO_MP.get(x[0][2], 0.0), x[0][0], x[0][1], x[0][3])
    ):
        total_ms_m, total_ms_s = mean_std([float(r["total_ms"]) for r in rows])
        kernel_ms_m, kernel_ms_s = mean_std([float(r["kernel_ms"]) for r in rows])
        transfer_ms_m, transfer_ms_s = mean_std([float(r["transfer_ms"]) for r in rows])
        thr_m, thr_s = mean_std([float(r["throughput"]) for r in rows])

        powers = [float(r["power_w"]) for r in rows if r["power_w"] not in ("NA", "", "None")]
        power_m, power_s = mean_std(powers) if powers else (float("nan"), float("nan"))

        imgs_per_sec = 1000.0 / total_ms_m if total_ms_m > 0 else 0.0
        imgs_per_sec_std = imgs_per_sec * (total_ms_s / total_ms_m) if total_ms_m > 0 else 0.0

        if not math.isnan(power_m) and power_m > 0:
            energy_j = power_m * (total_ms_m / 1000.0)
            imgs_per_j = 1.0 / energy_j if energy_j > 0 else 0.0
        else:
            energy_j = float("nan")
            imgs_per_j = float("nan")

        mp = SIZE_TO_MP.get(size, 0.0)
        # 46 FLOPs/pixel for k=7 separable Gaussian (14+14) + Sobel 3x3 (~17) + Threshold (1)
        gflops = (46.0 * mp * 1e6) / (kernel_ms_m * 1e-3) / 1e9 if kernel_ms_m > 0 else 0.0

        seq_m = seq_means.get(size, float("nan"))
        speedup = (seq_m / total_ms_m) if (not math.isnan(seq_m) and total_ms_m > 0) else float("nan")
        efficiency = (speedup / tr) if not math.isnan(speedup) else float("nan")
        efficiency_pct = (efficiency * 100.0) if not math.isnan(efficiency) else float("nan")

        # Karp-Flatt serial fraction f = (1/S_p - 1/p) / (1 - 1/p) using parallel speedup vs P=1 of same impl
        p1_m = self_p1_means.get((impl, size), float("nan"))
        if tr > 1 and not math.isnan(p1_m) and total_ms_m > 0:
            sp_self = p1_m / total_ms_m
            karp_flatt = ((1.0 / sp_self) - (1.0 / tr)) / (1.0 - (1.0 / tr))
        else:
            karp_flatt = float("nan")

        max_err = max(int(r["error"]) for r in rows)

        summary_rows.append({
            "platform": plat,
            "implementation": impl,
            "size": size,
            "mp": mp,
            "threads_or_ranks": tr,
            "n_runs": len(rows),
            "total_ms_mean": total_ms_m,
            "total_ms_std": total_ms_s,
            "kernel_ms_mean": kernel_ms_m,
            "transfer_ms_mean": transfer_ms_m,
            "throughput_mps_mean": thr_m,
            "throughput_mps_std": thr_s,
            "gflops": gflops,
            "images_per_sec": imgs_per_sec,
            "images_per_sec_std": imgs_per_sec_std,
            "power_w_mean": power_m,
            "energy_per_img_j": energy_j,
            "images_per_joule": imgs_per_j,
            "speedup": speedup,
            "efficiency": efficiency,
            "efficiency_pct": efficiency_pct,
            "karp_flatt": karp_flatt,
            "max_error": max_err,
        })

    # Write summary CSV
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(summary_rows[0].keys()) if summary_rows else []
    with args.out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in summary_rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) and not math.isnan(v) else ("NA" if isinstance(v, float) else v))
                        for k, v in r.items()})

    # Calculate GPU vs CPU break-even image size (best CPU threads vs GPU resident & GPU streams)
    cpu_by_mp: Dict[float, float] = {}
    for r in summary_rows:
        if r["implementation"] == "cpu_p13_omp_avx2":
            mp = r["mp"]
            if mp not in cpu_by_mp or r["total_ms_mean"] < cpu_by_mp[mp]:
                cpu_by_mp[mp] = r["total_ms_mean"]

    breakeven_notes = []
    for gpu_impl in ("gpu_p15_staged", "gpu_p15_resident", "gpu_p15_streams"):
        gpu_by_mp = {r["mp"]: r["total_ms_mean"] for r in summary_rows if r["implementation"] == gpu_impl}
        common_mps = sorted(set(cpu_by_mp.keys()) & set(gpu_by_mp.keys()))
        crossover: Optional[float] = None
        # Find the point from which GPU stays <= CPU for all remaining larger tested sizes
        diffs = [gpu_by_mp[mp] - cpu_by_mp[mp] for mp in common_mps]
        for i in range(len(common_mps)):
            if all(d <= 0 for d in diffs[i:]):
                if i == 0:
                    crossover = common_mps[0]
                else:
                    mp0, mp1 = common_mps[i - 1], common_mps[i]
                    d0, d1 = diffs[i - 1], diffs[i]
                    frac = d0 / (d0 - d1) if (d0 - d1) != 0 else 0.0
                    crossover = mp0 + frac * (mp1 - mp0)
                break
        if crossover is not None:
            breakeven_notes.append(f"- `{gpu_impl}` beats best CPU (`cpu_p13_omp_avx2`) starting at **~{crossover:.3f} MP** (transfer time included).")
        else:
            breakeven_notes.append(f"- `{gpu_impl}` did NOT beat best CPU consistently across tested sizes up to {max(common_mps) if common_mps else 0} MP.")

    # Write markdown summary report
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Team 16 (P16) Results Summary",
        "",
        "## Break-Even Image Size (GPU vs Best CPU, Transfer Time Counted)",
        "",
        *breakeven_notes,
        "",
        "## 8.2 Summary of Metrics (1 MP, 4 MP, 16 MP, 36 MP, 100 MP)",
        "",
        "*(Karp-Flatt serial fraction $f = (1/S_p - 1/p)/(1 - 1/p)$ uses intra-implementation parallel speedup $S_p = T(1)/T(p)$ for $p > 1$ where $T(1)$ was measured.)*",
        "",
        "| Size | Platform | Implementation | T/R | Exec Time (ms, mean ± SD) | Speedup vs Seq | Eff. (%) | Throughput (MP/s) | Throughput (GFLOP/s) | Karp-Flatt f |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary_rows:
        if r["size"] not in ("1MP", "4MP", "16MP", "36MP", "100MP"):
            continue
        def fmt(val, p=2):
            return "NA" if (isinstance(val, float) and math.isnan(val)) else f"{val:.{p}f}"
        lines.append(
            f"| {r['size']} | {r['platform']} | `{r['implementation']}` | {r['threads_or_ranks']} | "
            f"{r['total_ms_mean']:.2f} ± {r['total_ms_std']:.2f} | {fmt(r['speedup'])}x | "
            f"{fmt(r['efficiency_pct'], 1)}% | {r['throughput_mps_mean']:.2f} | {r['gflops']:.2f} | {fmt(r['karp_flatt'], 4)} |"
        )

    lines.extend([
        "",
        "## Full Aggregated Metrics (Mean ± Std)",
        "",
        "| Size | Platform | Implementation | T/R | Total (ms) | Kernel (ms) | Transfer (ms) | Throughput (MP/s) | GFLOP/s | Images/s | Power (W) | Energy (J/img) | Images/J | Speedup | Eff. (%) | Karp-Flatt |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in summary_rows:
        def fmt(val, p=2):
            return "NA" if (isinstance(val, float) and math.isnan(val)) else f"{val:.{p}f}"
        lines.append(
            f"| {r['size']} | {r['platform']} | `{r['implementation']}` | {r['threads_or_ranks']} | "
            f"{r['total_ms_mean']:.2f} ± {r['total_ms_std']:.2f} | {r['kernel_ms_mean']:.2f} | {r['transfer_ms_mean']:.2f} | "
            f"{r['throughput_mps_mean']:.2f} | {r['gflops']:.2f} | {r['images_per_sec']:.2f} | {fmt(r['power_w_mean'])} | "
            f"{fmt(r['energy_per_img_j'], 4)} | {fmt(r['images_per_joule'])} | {fmt(r['speedup'])}x | {fmt(r['efficiency_pct'], 1)}% | {fmt(r['karp_flatt'], 4)} |"
        )
    args.out_md.write_text("\n".join(lines) + "\n")

    print("\n".join(breakeven_notes))
    print(f"[ok] Saved summary CSV -> {args.out_csv}")
    print(f"[ok] Saved summary Markdown -> {args.out_md}")


if __name__ == "__main__":
    main()
