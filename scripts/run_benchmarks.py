#!/usr/bin/env python3
"""Run Team 16 common baseline + end-to-end pipeline benchmarks and emit merge-ready CSV."""

import argparse
import csv
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Dict, List, Optional

from power_monitor import measure_cpu_power, measure_gpu_power


CSV_HEADER = [
    "cluster",
    "problem",
    "platform",
    "implementation",
    "dataset",
    "size",
    "threads_or_ranks",
    "run_id",
    "total_ms",
    "kernel_ms",
    "transfer_ms",
    "throughput",
    "error",
    "power_w",
]


def collect_hardware_and_stream(root: Path) -> Dict:
    info: Dict = {}
    try:
        info["lscpu"] = subprocess.check_output(["lscpu"], text=True)
    except Exception:
        info["lscpu"] = ""

    # Run STREAM benchmark
    stream_bin = root / "bin" / "stream_bench"
    if stream_bin.exists():
        stream_out = subprocess.check_output([str(stream_bin)], text=True)
        info["stream_raw"] = stream_out
        rates = {}
        for line in stream_out.splitlines():
            m = re.match(r"^(Copy|Scale|Add|Triad)\s+([0-9.]+)", line.strip())
            if m:
                rates[m.group(1)] = float(m.group(2))
        info["stream_gb_s"] = rates

        stream_csv = root / "results" / "raw" / "stream_results.csv"
        with stream_csv.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["function", "best_rate_gb_s"])
            for k, v in rates.items():
                w.writerow([k, v])

    # Run GPU info
    gpu_bin = root / "bin" / "gpu_info"
    if gpu_bin.exists():
        try:
            gpu_out = subprocess.check_output([str(gpu_bin)], text=True)
            info["gpu_raw"] = gpu_out
            gpu_props = {}
            for line in gpu_out.splitlines():
                if "=" in line:
                    k, v = line.split("=", 1)
                    gpu_props[k.strip()] = v.strip()
            info["gpu_props"] = gpu_props
        except Exception as e:
            info["gpu_error"] = str(e)

    # Toolchain versions
    for tool, cmd in [
        ("g++", ["g++", "--version"]),
        ("mpicxx", ["mpicxx", "--version"]),
        ("nvcc", ["nvcc", "--version"]),
    ]:
        try:
            info[f"{tool}_version"] = subprocess.check_output(cmd, text=True).splitlines()[0]
        except Exception:
            pass

    hw_json = root / "results" / "raw" / "hardware_summary.json"
    hw_json.write_text(json.dumps(info, indent=2))
    print(f"[ok] Saved hardware & STREAM metadata -> {hw_json}")
    return info


def parse_run_lines(stdout: str) -> List[Dict]:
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


def run_verify(cmd: List[str]) -> int:
    proc = subprocess.run(cmd + ["--verify", "--runs", "1", "--warmup", "0"], capture_output=True, text=True)
    if proc.returncode != 0:
        print(f"[warn] verify failed: {' '.join(cmd)}\n{proc.stderr}")
        return -1
    if proc.stderr.strip():
        print("   " + proc.stderr.strip())
    runs = parse_run_lines(proc.stdout)
    return runs[0]["error"] if runs else 0


def measure_steady_power(platform: str, cmd_for_power: List[str], min_duration_runs: int = 25) -> Optional[float]:
    """Run enough iterations so RAPL / nvidia-smi captures a clean steady-state power reading."""
    # Replace --runs X with larger count for power stability on fast sizes
    p_cmd = list(cmd_for_power)
    if "--runs" in p_cmd:
        idx = p_cmd.index("--runs")
        p_cmd[idx + 1] = str(min_duration_runs)
    else:
        p_cmd.extend(["--runs", str(min_duration_runs)])

    if platform == "GPU":
        _, watts, method = measure_gpu_power(p_cmd)
    else:
        _, watts, method = measure_cpu_power(p_cmd)
    return watts


def main():
    script_dir = Path(__file__).resolve().parent
    root = script_dir.parent

    parser = argparse.ArgumentParser(description="Run Team 16 benchmarks.")
    parser.add_argument("--sizes", type=str, default="0.0625MP,0.25MP,0.5MP,1MP,4MP,16MP,36MP",
                        help="Comma-separated dataset sizes")
    parser.add_argument("--runs", type=int, default=5, help="Timed runs per config (>=5 required, 10 preferred)")
    parser.add_argument("--warmup", type=int, default=3, help="Warmup runs ignored")
    parser.add_argument("--kernel", type=int, default=7, help="Gaussian kernel size (3, 7, 15)")
    parser.add_argument("--threads", type=str, default="1,2,4,8,16", help="OpenMP thread counts for scaling")
    parser.add_argument("--ranks", type=str, default="1,2,4,8,16", help="MPI rank counts for scaling")
    parser.add_argument("--skip-seq-large", action="store_true",
                        help="Skip sequential baseline for >=36MP if already very slow (not recommended for final)")
    parser.add_argument("--out", type=Path, default=root / "results" / "raw" / "team16_p16_results.csv")
    args = parser.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    collect_hardware_and_stream(root)

    sizes = [s.strip() for s in args.sizes.split(",") if s.strip()]
    thread_list = [int(t) for t in args.threads.split(",") if t.strip()]
    rank_list = [int(r) for r in args.ranks.split(",") if r.strip()]
    # Prefer physical cores (8 on Ryzen 7 4800H) for non-sweep sizes to avoid SMT overhead on small images
    best_cpu_threads = 8 if 8 in thread_list else max(thread_list)
    max_ranks = max(rank_list)

    all_rows: List[List] = []

    def execute_and_record(platform: str, impl: str, size_label: str, img_path: Path,
                           threads_or_ranks: int, base_cmd: List[str], do_verify: bool = True):
        err_val = run_verify(base_cmd) if (do_verify and impl != "seq_baseline") else 0

        timed_cmd = base_cmd + ["--runs", str(args.runs), "--warmup", str(args.warmup)]
        if platform == "GPU":
            proc, watts, pmethod = measure_gpu_power(timed_cmd)
        else:
            proc, watts, pmethod = measure_cpu_power(timed_cmd)

        if proc.returncode != 0:
            print(f"[error] {impl} {size_label} (t/r={threads_or_ranks}): {proc.stderr}")
            return

        runs = parse_run_lines(proc.stdout)
        # If timed run was too short for power polling (<0.25s), take a sustained power burst
        total_exec_ms = sum(r["total_ms"] for r in runs)
        if watts is None or total_exec_ms < 250.0:
            burst_runs = 40 if platform == "GPU" else 25
            burst_watts = measure_steady_power(platform, base_cmd + ["--warmup", "2"], min_duration_runs=burst_runs)
            if burst_watts is not None:
                watts = burst_watts
                pmethod = f"{pmethod}_burst"

        power_str = f"{watts:.2f}" if watts is not None else "NA"
        mean_ms = sum(r["total_ms"] for r in runs) / max(len(runs), 1)
        print(f"[ok] {platform:3s} | {impl:20s} | {size_label:8s} | t/r={threads_or_ranks:2d} | "
              f"mean={mean_ms:8.3f} ms | power={power_str} W ({pmethod}) | err={err_val}")

        for r in runs:
            all_rows.append([
                "D",
                "P16",
                platform,
                impl,
                "5.3.01",
                size_label,
                threads_or_ranks,
                r["run_id"],
                f"{r['total_ms']:.4f}",
                f"{r['kernel_ms']:.4f}",
                f"{r['transfer_ms']:.4f}",
                f"{r['throughput']:.4f}",
                err_val,
                power_str,
            ])

    for size_label in sizes:
        img_path = root / "data" / f"img_{size_label}.pgm"
        if not img_path.exists():
            print(f"[skip] Missing dataset {img_path} (run scripts/prepare_datasets.py first)")
            continue

        # 1. Sequential baseline (-O3)
        if not (args.skip_seq_large and size_label in ("36MP", "100MP")):
            execute_and_record(
                "CPU", "seq_baseline", size_label, img_path, 1,
                [str(root / "bin" / "pipeline_seq"), str(img_path), "--kernel", str(args.kernel)],
                do_verify=False,
            )

        # 2. Best CPU (P13): run at physical-core count (8) across all sizes, plus thread sweep on 4MP & 16MP
        sweep_threads = thread_list if size_label in ("4MP", "16MP") else [best_cpu_threads]
        for th in sorted(set(sweep_threads)):
            execute_and_record(
                "CPU", "cpu_p13_omp_avx2", size_label, img_path, th,
                [str(root / "bin" / "pipeline_cpu_p13"), str(img_path),
                 "--kernel", str(args.kernel), "--threads", str(th)],
            )

        # 3. Best MPI (P14): run at 8 ranks (physical cores) across sizes >= 1MP, plus rank sweep on 4MP & 16MP
        # Note: OpenMPI oversubscribe allows 16 ranks on 8c/16t machine cleanly
        if size_label not in ("0.0625MP",):
            sweep_ranks = rank_list if size_label in ("4MP", "16MP") else [min(8, max_ranks)]
            for rk in sorted(set(sweep_ranks)):
                execute_and_record(
                    "MPI", "mpi_p14_2d_overlap", size_label, img_path, rk,
                    ["mpirun", "--oversubscribe", "-np", str(rk),
                     str(root / "bin" / "pipeline_mpi_p14"), str(img_path), "--kernel", str(args.kernel)],
                )

        # 4. Best GPU (P15) variants: staged vs resident vs streams
        for gpu_mode in ("staged", "resident", "streams"):
            execute_and_record(
                "GPU", f"gpu_p15_{gpu_mode}", size_label, img_path, 1,
                [str(root / "bin" / "pipeline_gpu_p15"), str(img_path),
                 "--mode", gpu_mode, "--kernel", str(args.kernel)],
            )

    with args.out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(CSV_HEADER)
        w.writerows(all_rows)

    print(f"\n[done] Wrote {len(all_rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
