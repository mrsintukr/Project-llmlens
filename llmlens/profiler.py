"""One `llmlens profile` run: fingerprint -> gguf -> context ramp -> cliff -> store.

This is the only module that knows the order of operations. Everything it
talks to (Ollama client, database, GPU source, clock, gguf-inspect) is passed
in, so the whole run can be tested offline with fakes.

Two speeds are measured because they hit different hardware limits:
  prefill (prompt eval)  all prompt tokens are processed together in big
                         matrix multiplications -> limited by GPU compute.
  decode                 one token at a time; every token must read all the
                         weights and the whole KV cache from memory -> limited
                         by memory bandwidth. VRAM on a GTX 1650 moves 128-192
                         GB/s; system RAM over PCIe is several times slower,
                         so decode collapses as soon as part of the model or
                         cache leaves VRAM.
"""

from __future__ import annotations

import shutil
import sqlite3
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from llmlens import __version__, gguf, prompts, storage
from llmlens.backend import BackendError, GenerateResult, ModelNotFound, OllamaClient
from llmlens.cliff_detector import CliffResult, StepSummary, detect, explain
from llmlens.hardware import fingerprint
from llmlens.stats import max_or_none, mean_or_none, median, ns_to_ms, rate
from llmlens.telemetry import NoGpu, NvidiaSmiStream, Sample, Sampler, read_memory

DEFAULT_CONTEXTS = (512, 2048, 4096, 8192, 16384)
CALIBRATION_BODY_CHARS = (600, 3000)
FALLBACK_CHARS_PER_TOKEN = 4.0
FALLBACK_OVERHEAD_TOKENS = 30
LOW_CONFIDENCE_EVAL_TOKENS = 32


@dataclass
class ProfileSettings:
    contexts: list[int] = field(default_factory=lambda: list(DEFAULT_CONTEXTS))
    repeats: int = 2
    num_predict: int = 128
    interval_ms: int = 250
    timeout_s: float = 600.0
    gguf_path: Path | None = None
    use_gguf: bool = True
    seed: int = 42
    temperature: float = 0.0

    def to_json(self) -> dict:
        d = asdict(self)
        d["gguf_path"] = str(self.gguf_path) if self.gguf_path else None
        return d


@dataclass
class StepResult:
    context: int
    status: str                         # ok | error | skipped
    repeats: list[dict] = field(default_factory=list)
    error: str | None = None
    warnings: list[str] = field(default_factory=list)
    predicted_mib: float | None = None
    flags: list[str] = field(default_factory=list)
    speed_ratio: float | None = None

    def _med(self, key: str) -> float | None:
        return median(r.get(key) for r in self.repeats)

    def _max(self, key: str):
        return max_or_none(r.get(key) for r in self.repeats)

    def last(self, key: str):
        return self.repeats[-1].get(key) if self.repeats else None

    def summary(self, vram_total_mib: int | None) -> StepSummary:
        return StepSummary(
            context=self.context, ok=self.status == "ok",
            decode_tps=self._med("decode_tps"),
            peak_vram_mib=self._max("peak_vram_mib"),
            vram_total_mib=vram_total_mib,
            peak_swap_mib=self._max("peak_swap_mib"),
            size=self.last("size_bytes"), size_vram=self.last("size_vram_bytes"),
        )

    def to_json(self) -> dict:
        return {
            "context_length": self.context, "status": self.status,
            "prompt_tokens": self._med("prompt_tokens"),
            "ttft_ms": self._med("ttft_ms"),
            "prompt_tps": self._med("prompt_tps"),
            "decode_tps": self._med("decode_tps"),
            "wall_decode_tps": self._med("wall_decode_tps"),
            "speed_ratio": self.speed_ratio,
            "peak_vram_mib": self._max("peak_vram_mib"),
            "peak_ram_mib": self._max("peak_ram_mib"),
            "peak_swap_mib": self._max("peak_swap_mib"),
            "peak_gpu_temp_c": self._max("peak_gpu_temp_c"),
            "size_bytes": self.last("size_bytes"),
            "size_vram_bytes": self.last("size_vram_bytes"),
            "ollama_context_length": self.last("ollama_context_length"),
            "predicted_mib": self.predicted_mib,
            "repeats": len(self.repeats),
            "flags": self.flags, "error": self.error, "warnings": self.warnings,
        }


@dataclass
class RunSummary:
    run_id: int
    status: str
    model: str
    hardware: dict
    backend_version: str | None
    model_details: dict | None
    steps: list[StepResult]
    cliff: CliffResult
    explanation: str
    warnings: list[str]
    db_path: str

    def to_json(self) -> dict:
        return {
            "schema_version": 1, "run_id": self.run_id, "status": self.status,
            "model": self.model, "hardware": self.hardware,
            "backend": {"name": "ollama", "version": self.backend_version},
            "model_details": self.model_details,
            "steps": [s.to_json() for s in self.steps],
            "cliff": self.cliff.to_json(), "explanation": self.explanation,
            "warnings": self.warnings, "db_path": self.db_path,
        }


@dataclass
class Calibration:
    chars_per_token: float
    overhead_tokens: float

    def prompt_chars(self, tokens: int) -> int:
        """Characters of full prompt text expected to produce `tokens` tokens."""
        return max(1, int((tokens - self.overhead_tokens) * self.chars_per_token))


def check_file(path: Path) -> str:
    """'ok', 'permission' or 'missing'.

    Ollama's Linux installer runs as its own `ollama` user and keeps models
    in /usr/share/ollama, which other users may not be allowed to read.
    Path.is_file() returns False in that case too, so open the file to tell
    "no permission" apart from "not there".
    """
    try:
        with open(path, "rb"):
            return "ok"
    except PermissionError:
        return "permission"
    except OSError:
        return "missing"


def log_stderr(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def model_max_context(show: dict, gguf_report: dict | None) -> int | None:
    if gguf_report:
        m = (gguf_report.get("model") or {}).get("max_ctx")
        if isinstance(m, int) and m > 0:
            return m
    info = show.get("model_info") or {}
    arch = info.get("general.architecture")
    v = info.get(f"{arch}.context_length") if arch else None
    return v if isinstance(v, int) and v > 0 else None


def peaks(window: list[Sample]) -> dict:
    return {
        "peak_vram_mib": max_or_none(s.vram_used_mib for s in window),
        "peak_ram_mib": max_or_none(s.ram_used_mib for s in window),
        "peak_swap_mib": max_or_none(s.swap_used_mib for s in window),
        "peak_gpu_temp_c": max_or_none(s.gpu_temp_c for s in window),
        "mean_gpu_util_pct": mean_or_none(s.gpu_util_pct for s in window),
    }


def wall_decode_tps(r: GenerateResult) -> float | None:
    """Cross-check of Ollama's decode speed from our own timestamps.

    N tokens arrive at N moments; the time between the first and the last
    covers N - 1 token intervals.
    """
    n = r.eval_count if r.eval_count else r.n_chunks
    if not n or n < 2 or r.first_token_t is None or r.last_token_t is None:
        return None
    span = r.last_token_t - r.first_token_t
    return (n - 1) / span if span > 0 else None


class Profiler:
    def __init__(self, client: OllamaClient, conn: sqlite3.Connection, *, db_path: str = "",
                 hardware_fn: Callable[[], dict] = fingerprint,
                 gpu_factory: Callable[[int], Any] | None = None,
                 mem: Callable = read_memory,
                 clock: Callable[[], float] = time.monotonic,
                 find_gguf_binary: Callable[[], Path | None] = gguf.find_binary,
                 run_gguf: Callable[..., dict] = gguf.inspect,
                 check_file: Callable[[Path], str] = check_file,
                 which: Callable[[str], str | None] = shutil.which,
                 start_sampler_thread: bool = True,
                 sleep: Callable[[float], None] = time.sleep,
                 log: Callable[[str], None] = log_stderr):
        self.client = client
        self.conn = conn
        self.db_path = db_path
        self.hardware_fn = hardware_fn
        self.gpu_factory = gpu_factory or (lambda ms: NvidiaSmiStream(ms))
        self.mem = mem
        self.clock = clock
        self.find_gguf_binary = find_gguf_binary
        self.run_gguf = run_gguf
        self.check_file = check_file
        self.which = which
        self.start_sampler_thread = start_sampler_thread
        self.sleep = sleep
        self.log = log

    # ------------------------------------------------------------ setup

    def _gguf_report(self, model: str, show: dict, s: ProfileSettings,
                     warnings: list[str]) -> dict | None:
        if not s.use_gguf:
            return None
        path = s.gguf_path
        if path is None:
            path = gguf.path_from_modelfile(show.get("modelfile") or "")
            if path is None:
                warnings.append("could not find the model's GGUF path in Ollama's modelfile;"
                                " pass --gguf PATH for memory predictions")
                return None
            state = self.check_file(path)
            if state == "permission":
                warnings.append(f"no permission to read the GGUF file {path} (Ollama's own"
                                " folder); run: sudo chmod -R a+rX /usr/share/ollama &&"
                                " sudo chmod a+x /usr/share/ollama/.ollama")
                return None
            if state != "ok":
                warnings.append(f"GGUF file {path} is not visible from here (is Ollama running"
                                " in another OS?); pass --gguf PATH for memory predictions")
                return None
        binary = self.find_gguf_binary()
        if binary is None:
            warnings.append("gguf-inspect not found (run `make` in c_core/ or set"
                            " LLMLENS_GGUF_INSPECT); no memory predictions")
            return None
        try:
            return self.run_gguf(binary, path, s.contexts)
        except gguf.GgufInspectError as e:
            warnings.append(f"gguf-inspect failed ({e.code or 'error'}): {e}; no memory predictions")
            return None

    def _calibrate(self, model: str, run_id: int, s: ProfileSettings,
                   warnings: list[str]) -> Calibration:
        """Measure characters per token with two prompt sizes.

        Using two sizes separates the fixed cost (chat template tokens)
        from the per-character cost:
            tokens = overhead + chars / chars_per_token
        """
        points = []
        try:
            for i, body_chars in enumerate(CALIBRATION_BODY_CHARS):
                p = prompts.build_prompt(prompts.nonce(run_id, 0, i, s.seed),
                                         prompts.filler(body_chars, s.seed))
                r = self.client.generate(model, p, self._options(s, 4096, num_predict=1))
                if r.prompt_eval_count:
                    points.append((len(p), r.prompt_eval_count))
        except BackendError as e:
            warnings.append(f"calibration failed ({e}); assuming {FALLBACK_CHARS_PER_TOKEN} chars/token")
            return Calibration(FALLBACK_CHARS_PER_TOKEN, FALLBACK_OVERHEAD_TOKENS)
        if len(points) == 2 and points[1][1] > points[0][1]:
            (c1, t1), (c2, t2) = points
            cpt = (c2 - c1) / (t2 - t1)
            overhead = max(0.0, t1 - c1 / cpt)
            if 1.5 <= cpt <= 10:
                return Calibration(cpt, overhead)
        warnings.append(f"calibration gave unusable token counts {points};"
                        f" assuming {FALLBACK_CHARS_PER_TOKEN} chars/token")
        return Calibration(FALLBACK_CHARS_PER_TOKEN, FALLBACK_OVERHEAD_TOKENS)

    @staticmethod
    def _options(s: ProfileSettings, num_ctx: int, num_predict: int | None = None) -> dict:
        # temperature 0 + fixed seed: same prompt -> same tokens, so every
        # quantization does the same amount of work.
        return {"num_ctx": num_ctx, "num_predict": num_predict or s.num_predict,
                "temperature": s.temperature, "seed": s.seed}

    # ------------------------------------------------------------ one request

    def _measure(self, model: str, sampler: Sampler, run_id: int, context: int,
                 rep: int, body_chars: int, s: ProfileSettings) -> tuple[dict, GenerateResult, str]:
        prompt = prompts.build_prompt(prompts.nonce(run_id, context, rep, s.seed),
                                      prompts.filler(body_chars, s.seed + context))
        sampler.set_phase("prefill")
        start = sampler.mark()
        sampler.tick()
        try:
            r = self.client.generate(model, prompt, self._options(s, context),
                                     on_first_token=lambda: sampler.set_phase("decode"))
        finally:
            sampler.tick()
            end = sampler.mark()
            sampler.set_phase("idle")
        row: dict[str, Any] = {
            "context_length": context, "repeat": rep, "status": "ok",
            "prompt_tokens": r.prompt_eval_count, "cached_tokens": r.prompt_eval_cached_count,
            "eval_tokens": r.eval_count, "ttft_ms": r.ttft_ms,
            # prompt_eval_duration covers only tokens not taken from Ollama's cache.
            "prompt_tps": rate((r.prompt_eval_count or 0) - r.prompt_eval_cached_count or None,
                               r.prompt_eval_duration_ns),
            "decode_tps": rate(r.eval_count, r.eval_duration_ns),
            "wall_decode_tps": wall_decode_tps(r),
            "load_ms": ns_to_ms(r.load_duration_ns), "total_ms": ns_to_ms(r.total_duration_ns),
            "done_reason": r.done_reason,
            "low_confidence": (r.eval_count or 0) < LOW_CONFIDENCE_EVAL_TOKENS,
            "warnings": [],
        }
        row.update(peaks(sampler.window(start, end)))
        return row, r, prompt

    def _run_step(self, model: str, sampler: Sampler, run_id: int, context: int,
                  cal: Calibration, s: ProfileSettings, predicted: float | None) -> StepResult:
        step = StepResult(context, "ok", predicted_mib=predicted)
        target = prompts.target_tokens(context, s.num_predict)
        body = max(1, cal.prompt_chars(target) - prompts.PROMPT_OVERHEAD_CHARS)
        sampler.set_context(context)
        try:
            # Changing num_ctx makes Ollama reload the model. The warm-up
            # pays that load cost so it doesn't pollute TTFT.
            sampler.set_phase("warmup")
            self.client.generate(model, prompts.nonce(run_id, context, 0, s.seed) + "\nSay OK.",
                                 self._options(s, context, num_predict=8))
            sampler.set_phase("idle")
            resized = False
            for rep in range(1, s.repeats + 1):
                row, r, _ = self._measure(model, sampler, run_id, context, rep, body, s)
                if not prompts.within(r.prompt_eval_count, target) and not resized and r.prompt_eval_count:
                    # Scale the body by how far off we were and measure again.
                    body = max(1, int(body * target / r.prompt_eval_count))
                    resized = True
                    row, r, _ = self._measure(model, sampler, run_id, context, rep, body, s)
                if not prompts.within(r.prompt_eval_count, target):
                    row["warnings"].append(f"prompt was {r.prompt_eval_count} tokens, target {target}")
                # The chat template (e.g. Qwen's fixed system prompt) comes before
                # our nonce, so Ollama always reuses those few tokens. Only warn
                # when more than the template was cached.
                if r.prompt_eval_cached_count > cal.overhead_tokens + 8:
                    row["warnings"].append(f"{r.prompt_eval_cached_count} prompt tokens came from"
                                           " Ollama's cache; prefill speed may be too high")
                if row["low_confidence"]:
                    row["warnings"].append(f"only {r.eval_count} tokens generated;"
                                           " decode speed is low-confidence")
                loaded = self.client.find_loaded(model)
                if loaded is not None:
                    row.update(size_bytes=loaded.size, size_vram_bytes=loaded.size_vram,
                               ollama_context_length=loaded.context_length)
                    if loaded.context_length and loaded.context_length != context:
                        row["warnings"].append(f"Ollama used context {loaded.context_length},"
                                               f" not {context}")
                row["predicted_mib"] = predicted
                storage.insert_step(self.conn, run_id, row)
                storage.insert_samples(self.conn, run_id, sampler.drain())
                step.repeats.append(row)
                for w in row["warnings"]:
                    if w not in step.warnings:
                        step.warnings.append(w)
                self.log(self._progress(row, s.repeats))
        except BackendError as e:
            sampler.set_phase("idle")
            step.status = "error" if not step.repeats else "ok"
            step.error = str(e)
            if not step.repeats:
                storage.insert_step(self.conn, run_id, {"context_length": context, "repeat": 0,
                                                        "status": "error", "error": str(e),
                                                        "predicted_mib": predicted})
            else:
                step.warnings.append(f"repeat failed: {e}")
            self.log(f"  ctx {context}: ERROR {e}")
        storage.insert_samples(self.conn, run_id, sampler.drain())
        return step

    @staticmethod
    def _progress(row: dict, repeats: int) -> str:
        def f(v, fmt):
            return "-" if v is None else format(v, fmt)
        return (f"  ctx {row['context_length']:>6} rep {row['repeat']}/{repeats}:"
                f" prompt {f(row['prompt_tokens'], 'd')} tok,"
                f" TTFT {f(row['ttft_ms'], '.0f')} ms,"
                f" prefill {f(row['prompt_tps'], '.1f')} tok/s,"
                f" decode {f(row['decode_tps'], '.1f')} tok/s,"
                f" VRAM peak {f(row.get('peak_vram_mib'), 'd')} MiB")

    # ------------------------------------------------------------ run

    def run(self, model: str, s: ProfileSettings) -> RunSummary:
        warnings: list[str] = []
        hardware = self.hardware_fn()
        backend_version = self.client.version()          # BackendUnreachable -> CLI exit 2
        show = self.client.show(model)                    # ModelNotFound -> CLI exit 3
        details = show.get("details") if isinstance(show.get("details"), dict) else None

        if hardware.get("gpu") is None:
            warnings.append("nvidia-smi not available: GPU telemetry disabled (CPU-only mode)")
        if hardware.get("wsl") and self.which("ollama") is None:
            warnings.append("Ollama does not seem to be installed inside WSL; if it runs on"
                            " Windows, RAM/swap numbers describe WSL, not Ollama")

        report = self._gguf_report(model, show, s, warnings)
        predicted = gguf.predicted_mib(report) if report else {}
        max_ctx = model_max_context(show, report)

        try:
            self.client.unload(model)
            self.sleep(1.0)   # give the driver a moment to release VRAM
        except BackendError:
            pass

        gpu = self.gpu_factory(s.interval_ms) if hardware.get("gpu") else NoGpu()
        if hasattr(gpu, "start"):
            if not gpu.start():
                warnings.append("could not start nvidia-smi; GPU telemetry disabled")
        sampler = Sampler(s.interval_ms, gpu, self.mem, self.clock)
        steps: list[StepResult] = []
        run_id: int | None = None
        status = "failed"
        try:
            self._wait_for_first_gpu_reading(gpu)
            base = sampler.tick()
            baseline = {"vram_used_mib": base.vram_used_mib, "ram_used_mib": base.ram_used_mib,
                        "swap_used_mib": base.swap_used_mib}
            run_id = storage.create_run(
                self.conn, kind="profile", model=model, backend="ollama",
                backend_url=self.client.host, backend_version=backend_version,
                llmlens_version=__version__, hardware=hardware, settings=s.to_json(),
                model_details=details, gguf=report, baseline=baseline, warnings=warnings)
            self.log(f"run {run_id}: profiling {model} at contexts {s.contexts}")
            if self.start_sampler_thread:
                sampler.start()
            cal = self._calibrate(model, run_id, s, warnings)
            self.log(f"  calibration: {cal.chars_per_token:.2f} chars/token,"
                     f" {cal.overhead_tokens:.0f} template tokens")
            for context in s.contexts:
                if max_ctx is not None and context > max_ctx:
                    msg = f"context {context} exceeds the model maximum {max_ctx}; skipped"
                    warnings.append(msg)
                    storage.insert_step(self.conn, run_id, {"context_length": context, "repeat": 0,
                                                            "status": "skipped", "error": msg})
                    steps.append(StepResult(context, "skipped", error=msg))
                    continue
                steps.append(self._run_step(model, sampler, run_id, context, cal, s,
                                            predicted.get(context)))
            status = self._status(steps)
        except KeyboardInterrupt:
            status = "interrupted"
            raise
        finally:
            sampler.stop()
            if hasattr(gpu, "stop"):
                gpu.stop()
            if run_id is not None:
                storage.insert_samples(self.conn, run_id, sampler.drain())
                vram_total = (hardware.get("gpu") or {}).get("vram_total_mib")
                cliff = detect([st.summary(vram_total) for st in steps], baseline["swap_used_mib"])
                for st in steps:
                    st.flags = cliff.flags.get(st.context, [])
                    st.speed_ratio = cliff.speed_ratio.get(st.context)
                for st in steps:
                    warnings.extend(f"ctx {st.context}: {w}" for w in st.warnings)
                storage.finish_run(self.conn, run_id, status=status, cliff=cliff.to_json(),
                                   warnings=warnings)

        return RunSummary(run_id=run_id, status=status, model=model, hardware=hardware,
                          backend_version=backend_version, model_details=details, steps=steps,
                          cliff=cliff, explanation=explain(cliff), warnings=warnings,
                          db_path=self.db_path)

    def _wait_for_first_gpu_reading(self, gpu, timeout_s: float = 3.0) -> None:
        """nvidia-smi needs a moment to print its first line."""
        if not getattr(gpu, "available", False):
            return
        deadline = time.monotonic() + timeout_s
        while gpu.latest() is None and time.monotonic() < deadline:
            time.sleep(0.05)

    @staticmethod
    def _status(steps: list[StepResult]) -> str:
        ran = [st for st in steps if st.status != "skipped"]
        ok = [st for st in ran if st.status == "ok"]
        if not ok:
            return "failed"
        if len(ok) < len(ran) or any(st.error for st in ok):
            return "partial"
        return "completed"


__all__ = ["Profiler", "ProfileSettings", "RunSummary", "StepResult", "ModelNotFound"]
