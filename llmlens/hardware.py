"""Hardware fingerprint: what machine produced a result.

Benchmarks are only comparable when you know the hardware, so every run
stores this next to its numbers.
"""

from __future__ import annotations

import os
import platform
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

from llmlens import __version__


def _read(path: str, read_text: Callable[[str], str]) -> str:
    try:
        return read_text(path)
    except OSError:
        return ""


def _default_read(path: str) -> str:
    return Path(path).read_text(errors="replace")


def parse_cpuinfo(text: str) -> tuple[str | None, int | None]:
    """CPU model name and physical core count from /proc/cpuinfo."""
    model = None
    cores: set[tuple[str, str]] = set()
    phys = core = None
    for line in text.splitlines():
        key, _, val = line.partition(":")
        key, val = key.strip(), val.strip()
        if key == "model name" and model is None:
            model = val
        elif key == "physical id":
            phys = val
        elif key == "core id":
            core = val
        elif not line.strip():
            if phys is not None and core is not None:
                cores.add((phys, core))
            phys = core = None
    if phys is not None and core is not None:
        cores.add((phys, core))
    return model, (len(cores) or None)


def is_wsl(proc_version: str) -> bool:
    return "microsoft" in proc_version.lower()


def gpu_info(run_cmd: Callable[..., subprocess.CompletedProcess] = subprocess.run) -> dict | None:
    """Name, total VRAM and driver of GPU 0, or None without nvidia-smi."""
    try:
        cp = run_cmd(["nvidia-smi", "--id=0", "--query-gpu=name,memory.total,driver_version",
                      "--format=csv,noheader,nounits"],
                     capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    if cp.returncode != 0 or not cp.stdout.strip():
        return None
    parts = [p.strip() for p in cp.stdout.strip().splitlines()[0].split(",")]
    if len(parts) != 3:
        return None
    try:
        total = int(float(parts[1]))
    except ValueError:
        total = None
    return {"name": parts[0], "vram_total_mib": total, "driver_version": parts[2]}


def fingerprint(run_cmd=subprocess.run, read_text=_default_read) -> dict:
    cpu_model, phys = parse_cpuinfo(_read("/proc/cpuinfo", read_text))
    mem = {}
    for line in _read("/proc/meminfo", read_text).splitlines():
        name, _, rest = line.partition(":")
        if rest.split() and rest.split()[0].isdigit():
            mem[name.strip()] = int(rest.split()[0]) // 1024
    return {
        "os": platform.system(),
        "kernel": platform.release(),
        "wsl": is_wsl(_read("/proc/version", read_text)),
        "cpu_model": cpu_model,
        "cpu_physical_cores": phys,
        "cpu_logical_cores": os.cpu_count(),
        "ram_total_mib": mem.get("MemTotal"),
        "swap_total_mib": mem.get("SwapTotal"),
        "gpu": gpu_info(run_cmd),
        "python": sys.version.split()[0],
        "llmlens_version": __version__,
    }
