#!/usr/bin/env python3
"""Run extra checklist experiments: tuning parameters, OpenCV library comparison, and weak scaling."""

import argparse
import csv
import subprocess
from pathlib import Path
from typing import Dict, List

from power_monitor import measure_cpu_power, measure_gpu_power

HEADER = [
    "experiment",
    "platform",
    "implementation",
    "size",
    "param_name",
    "param_value",
    "threads_or_ranks",
    "run_id",
    "total_ms",
    "kernel_ms",
    "transfer_ms",
    "throughput",
    "error",
    "power_w",
]


def parse_runs(stdout: str) -> List[Dict]:
    rows = []
    for line in stdout.splitlines():
        if line.startswith("RUN,"):
            parts = line.strip().split(",")
            if len(parts) >= 7:
                rows.append({
                    "run_id": int(parts[1]),
                    "total_ms": float(parts[2]),
                    "kernel_ms": float(parts[3]),
                    "transfer_ms": float(parts[4]),
                    "throughput": float(parts[5]),
                    "error": int(parts[6]),
                })
    return rows


def main():
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Run extra checklist experiments.")
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--out", type=Path, default=root / "results" / "raw" / "team16_extra_experiments.csv")
    args = parser.parse_args()

    rows_out: List[List] = []

    def run_case(exp: str, plat: str, impl: str, size: str, pname: str, pval: str, tr: int, cmd: List[str]):
        full_cmd = cmd + ["--runs", str(args.runs), "--warmup", str(args.warmup)]
        if plat == "GPU":
            proc, watts, _ = measure_gpu_power(full_cmd)
        else:
            proc, watts, _ = measure_cpu_power(full_cmd)
        if proc.returncode != 0:
            print(f"[error] {exp} {impl} {size} {pname}={pval}: {proc.stderr}")
            return
        runs = parse_runs(proc.stdout)
        mean_ms = sum(r["total_ms"] for r in runs) / max(len(runs), 1)
        pstr = f"{watts:.2f}" if watts is not None else "NA"
        print(f"[ok] {exp:14s} | {impl:18s} | {size:5s} | {pname}={pval:4s} | t/r={tr:2d} | mean={mean_ms:8.3f} ms | power={pstr} W")
        for r in runs:
            rows_out.append([
                exp, plat, impl, size, pname, pval, tr,
                r["run_id"], f"{r['total_ms']:.4f}", f"{r['kernel_ms']:.4f}",
                f"{r['transfer_ms']:.4f}", f"{r['throughput']:.4f}", r["error"], pstr,
            ])

    # 1. Tuning Parameter A: Gaussian Kernel Size (3, 7, 15) on 16MP
    img_16 = root / "data" / "img_16MP.pgm"
    for k in (3, 7, 15):
        run_case("tuning_kernel", "CPU", "cpu_p13_omp_avx2", "16MP", "kernel", str(k), 8,
                 [str(root / "bin" / "pipeline_cpu_p13"), str(img_16), "--kernel", str(k), "--threads", "8"])
        run_case("tuning_kernel", "GPU", "gpu_p15_resident", "16MP", "kernel", str(k), 1,
                 [str(root / "bin" / "pipeline_gpu_p15"), str(img_16), "--mode", "resident", "--kernel", str(k)])
        run_case("tuning_kernel", "GPU", "gpu_p15_streams", "16MP", "kernel", str(k), 1,
                 [str(root / "bin" / "pipeline_gpu_p15"), str(img_16), "--mode", "streams", "--kernel", str(k), "--streams", "4"])

    # 2. Tuning Parameter B: CUDA Stream Count (1, 2, 4, 8, 16) on 16MP (k=7)
    for ns in (1, 2, 4, 8, 16):
        run_case("tuning_streams", "GPU", "gpu_p15_streams", "16MP", "streams", str(ns), 1,
                 [str(root / "bin" / "pipeline_gpu_p15"), str(img_16), "--mode", "streams", "--kernel", "7", "--streams", str(ns)])

    # 3. Library Implementation Comparison: OpenCV 4.6.0 across 1MP..100MP (8 threads)
    for sz in ("1MP", "4MP", "16MP", "36MP", "100MP"):
        img_p = root / "data" / f"img_{sz}.pgm"
        run_case("library_opencv", "CPU", "opencv_lib", sz, "threads", "8", 8,
                 [str(root / "bin" / "pipeline_opencv"), str(img_p), "--kernel", "7", "--threads", "8"])

    # 4. Weak Scaling: 1 MP per thread/rank -> (1MP,1), (2MP,2), (4MP,4), (8MP,8), (16MP,16)
    for sz, tr in [("1MP", 1), ("2MP", 2), ("4MP", 4), ("8MP", 8), ("16MP", 16)]:
        img_p = root / "data" / f"img_{sz}.pgm"
        run_case("weak_scaling", "CPU", "cpu_p13_omp_avx2", sz, "work_per_worker", "1MP", tr,
                 [str(root / "bin" / "pipeline_cpu_p13"), str(img_p), "--kernel", "7", "--threads", str(tr)])
        run_case("weak_scaling", "MPI", "mpi_p14_2d_overlap", sz, "work_per_worker", "1MP", tr,
                 ["mpirun", "--oversubscribe", "-np", str(tr),
                  str(root / "bin" / "pipeline_mpi_p14"), str(img_p), "--kernel", "7"])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        w.writerows(rows_out)
    print(f"[done] Wrote {len(rows_out)} rows to {args.out}")


if __name__ == "__main__":
    main()
