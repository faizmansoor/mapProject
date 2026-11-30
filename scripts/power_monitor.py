#!/usr/bin/env python3
"""Measure CPU package power (RAPL via sysfs or perf) and GPU board power (nvidia-smi)."""

import os
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import List, Optional, Tuple


RAPL_SYSFS_CANDIDATES = [
    Path("/sys/class/powercap/intel-rapl:0/energy_uj"),
    Path("/sys/class/powercap/intel-rapl/intel-rapl:0/energy_uj"),
]


def read_rapl_uj() -> Optional[int]:
    for p in RAPL_SYSFS_CANDIDATES:
        try:
            if p.exists():
                return int(p.read_text().strip())
        except (PermissionError, OSError, ValueError):
            continue
    return None


def measure_cpu_power_rapl_sysfs(cmd: List[str], env=None) -> Tuple[subprocess.CompletedProcess, Optional[float]]:
    e0 = read_rapl_uj()
    if e0 is None:
        raise PermissionError("RAPL sysfs unreadable")
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
    t1 = time.perf_counter()
    e1 = read_rapl_uj()
    if e1 is None or e1 < e0:
        return proc, None
    dt = max(t1 - t0, 1e-6)
    joules = (e1 - e0) / 1e6
    return proc, joules / dt


def measure_cpu_power_perf(cmd: List[str], env=None) -> Tuple[subprocess.CompletedProcess, Optional[float]]:
    perf_cmd = ["perf", "stat", "-e", "power/energy-pkg/", "-x", ",", "--"] + cmd
    t0 = time.perf_counter()
    proc = subprocess.run(perf_cmd, capture_output=True, text=True, env=env)
    t1 = time.perf_counter()
    dt = max(t1 - t0, 1e-6)

    joules = None
    for line in proc.stderr.splitlines():
        if "power/energy-pkg" in line:
            parts = line.split(",")
            try:
                joules = float(parts[0])
            except (ValueError, IndexError):
                pass
    if joules is None:
        return proc, None
    return proc, joules / dt


def measure_cpu_power(cmd: List[str], env=None) -> Tuple[subprocess.CompletedProcess, Optional[float], str]:
    """Run cmd and return (CompletedProcess, avg_watts_or_None, method_note)."""
    if read_rapl_uj() is not None:
        proc, watts = measure_cpu_power_rapl_sysfs(cmd, env=env)
        if watts is not None:
            return proc, watts, "rapl_sysfs"

    # Try perf stat (non-root if perf_event_paranoid <= 0)
    proc_perf, watts_perf = measure_cpu_power_perf(cmd, env=env)
    if proc_perf.returncode == 0 and watts_perf is not None:
        return proc_perf, watts_perf, "perf_rapl"

    # Fallback: run without RAPL power
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
    return proc, None, "unavailable"


def query_gpu_power_w() -> Optional[float]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        val = out.splitlines()[0].strip()
        return float(val)
    except Exception:
        return None


def measure_gpu_power(cmd: List[str], env=None, poll_interval_s: float = 0.02) -> Tuple[subprocess.CompletedProcess, Optional[float], str]:
    """Run cmd while polling nvidia-smi power.draw in a background thread."""
    samples: List[float] = []
    stop_event = threading.Event()

    def poller():
        while not stop_event.is_set():
            p = query_gpu_power_w()
            if p is not None:
                samples.append(p)
            stop_event.wait(poll_interval_s)

    th = threading.Thread(target=poller, daemon=True)
    th.start()
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
    stop_event.set()
    th.join(timeout=1.0)

    if not samples:
        p = query_gpu_power_w()
        if p is not None:
            samples.append(p)
    if not samples:
        return proc, None, "unavailable"
    return proc, sum(samples) / len(samples), "nvidia_smi"


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 3 or sys.argv[1] not in ("cpu", "gpu"):
        print("Usage: power_monitor.py [cpu|gpu] <command...>")
        sys.exit(1)
    mode = sys.argv[1]
    cmd = sys.argv[2:]
    if mode == "cpu":
        proc, watts, method = measure_cpu_power(cmd)
    else:
        proc, watts, method = measure_gpu_power(cmd)
    print(f"METHOD={method} POWER_W={watts if watts is not None else 'NA'} EXIT={proc.returncode}")
    if proc.stdout:
        print(proc.stdout, end="")
    if proc.stderr:
        print(proc.stderr, file=sys.stderr, end="")
