"""Background hardware sampler: GPU (nvidia-smi) + RAM/swap (/proc/meminfo).

Why one long-running nvidia-smi: starting the program takes tens of
milliseconds (more on WSL2). With `-lms 250` it stays running and prints one
CSV line every 250 ms; a reader thread keeps only the newest line.

Why a separate sampler thread: the main thread is blocked reading the HTTP
stream while the model works, but we want samples *during* that time,
because that is when VRAM peaks.
"""

from __future__ import annotations

import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

GPU_QUERY = "memory.used,memory.total,utilization.gpu,temperature.gpu"
PHASES = ("idle", "warmup", "prefill", "decode")


@dataclass(frozen=True)
class GpuReading:
    vram_used_mib: int | None
    vram_total_mib: int | None
    util_pct: int | None
    temp_c: int | None


@dataclass(frozen=True)
class MemReading:
    ram_used_mib: int | None
    swap_used_mib: int | None


@dataclass(frozen=True)
class Sample:
    t_ms: int                   # milliseconds since the sampler's start
    context: int | None         # ramp step this sample belongs to
    phase: str
    vram_used_mib: int | None
    vram_total_mib: int | None
    gpu_util_pct: int | None
    gpu_temp_c: int | None
    ram_used_mib: int | None
    swap_used_mib: int | None


def _num(field: str) -> int | None:
    field = field.strip()
    if not field or field.startswith("[") or field.upper() in ("N/A", "NA"):
        return None
    try:
        return int(float(field))
    except ValueError:
        return None


def parse_gpu_line(line: str) -> GpuReading | None:
    """'3512, 4096, 87, 61' -> GpuReading. '[N/A]' fields become None.

    Returns None when the line is not a 4-field data line (e.g. an error).
    """
    parts = line.strip().split(",")
    if len(parts) != 4:
        return None
    vals = [_num(p) for p in parts]
    if all(v is None for v in vals):
        return None
    return GpuReading(*vals)


# ---------------------------------------------------------------- sources


class GpuSource(Protocol):
    def latest(self) -> GpuReading | None: ...


class NvidiaSmiStream:
    """Context manager around `nvidia-smi --query-gpu=... -lms N`."""

    def __init__(self, interval_ms: int, gpu_index: int = 0,
                 popen: Callable[..., subprocess.Popen] = subprocess.Popen):
        self.cmd = ["nvidia-smi", f"--id={gpu_index}", f"--query-gpu={GPU_QUERY}",
                    "--format=csv,noheader,nounits", f"--loop-ms={interval_ms}"]
        self._popen = popen
        self._proc: subprocess.Popen | None = None
        self._reader: threading.Thread | None = None
        self._latest: GpuReading | None = None
        self._lock = threading.Lock()
        self.available = False

    def start(self) -> bool:
        try:
            self._proc = self._popen(self.cmd, stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, text=True, bufsize=1)
        except (OSError, ValueError):
            self.available = False
            return False
        self.available = True
        self._reader = threading.Thread(target=self._read, name="nvidia-smi-reader", daemon=True)
        self._reader.start()
        return True

    def _read(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        for line in self._proc.stdout:
            reading = parse_gpu_line(line)
            if reading is not None:
                with self._lock:
                    self._latest = reading
        # Process ended (killed, or GPU vanished): stop reporting stale data.
        with self._lock:
            self._latest = None

    def latest(self) -> GpuReading | None:
        with self._lock:
            return self._latest

    def stop(self) -> None:
        proc, self._proc = self._proc, None
        if proc is None:
            return
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2)
        if self._reader is not None:
            self._reader.join(timeout=2)

    def __enter__(self) -> NvidiaSmiStream:
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()


class NoGpu:
    available = False

    def latest(self) -> GpuReading | None:
        return None


def parse_meminfo(text: str) -> MemReading:
    """RAM used = MemTotal - MemAvailable (same definition as psutil and `free`).

    MemAvailable already counts reclaimable page cache as free, so a large
    file cache does not look like memory pressure.
    """
    kb: dict[str, int] = {}
    for line in text.splitlines():
        name, _, rest = line.partition(":")
        fields = rest.split()
        if fields and fields[0].isdigit():
            kb[name.strip()] = int(fields[0])
    ram = swap = None
    if "MemTotal" in kb and "MemAvailable" in kb:
        ram = (kb["MemTotal"] - kb["MemAvailable"]) // 1024
    if "SwapTotal" in kb and "SwapFree" in kb:
        swap = (kb["SwapTotal"] - kb["SwapFree"]) // 1024
    return MemReading(ram, swap)


def read_memory(path: str = "/proc/meminfo") -> MemReading:
    try:
        return parse_meminfo(Path(path).read_text())
    except OSError:
        return MemReading(None, None)


# ---------------------------------------------------------------- sampler


class Sampler:
    """Takes one Sample per interval on a background thread.

    The main thread labels samples with set_context()/set_phase() and uses
    mark() before and after a request to find the samples taken during it.
    Pending samples are collected with drain() and written to SQLite by the
    main thread (sqlite3 connections should stay on one thread).
    """

    def __init__(self, interval_ms: int, gpu: GpuSource,
                 mem: Callable[[], MemReading] = read_memory,
                 clock: Callable[[], float] = time.monotonic):
        self.interval_s = interval_ms / 1000.0
        self.gpu = gpu
        self.mem = mem
        self.clock = clock
        self._t0 = clock()
        self._lock = threading.Lock()
        self._samples: list[Sample] = []
        self._pending: list[Sample] = []
        self._context: int | None = None
        self._phase = "idle"
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def set_context(self, context: int | None) -> None:
        with self._lock:
            self._context = context

    def set_phase(self, phase: str) -> None:
        with self._lock:
            self._phase = phase

    def tick(self) -> Sample:
        g = self.gpu.latest()
        m = self.mem()
        with self._lock:
            s = Sample(
                t_ms=int(round((self.clock() - self._t0) * 1000)),
                context=self._context, phase=self._phase,
                vram_used_mib=g.vram_used_mib if g else None,
                vram_total_mib=g.vram_total_mib if g else None,
                gpu_util_pct=g.util_pct if g else None,
                gpu_temp_c=g.temp_c if g else None,
                ram_used_mib=m.ram_used_mib, swap_used_mib=m.swap_used_mib,
            )
            self._samples.append(s)
            self._pending.append(s)
        return s

    def _loop(self) -> None:
        # Event.wait returns early when stop() is called, so shutdown is instant.
        while not self._stop.wait(self.interval_s):
            self.tick()

    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._loop, name="llmlens-sampler", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None

    def mark(self) -> int:
        with self._lock:
            return len(self._samples)

    def window(self, start: int, end: int) -> list[Sample]:
        with self._lock:
            return list(self._samples[start:end])

    def drain(self) -> list[Sample]:
        with self._lock:
            out, self._pending = self._pending, []
        return out
