"""llmlens command line: profile, inspect, doctor."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

from llmlens import __version__, gguf, storage
from llmlens.backend import BackendError, BackendUnreachable, ModelNotFound, OllamaClient, default_host
from llmlens.hardware import fingerprint
from llmlens.profiler import DEFAULT_CONTEXTS, Profiler, ProfileSettings, RunSummary

EXIT_OK, EXIT_USAGE, EXIT_UNREACHABLE, EXIT_NO_MODEL, EXIT_STEP_FAILED = 0, 1, 2, 3, 4
EXIT_INTERRUPTED = 130


class UsageError(Exception):
    pass


class Parser(argparse.ArgumentParser):
    """argparse exits with 2 on bad arguments; llmlens uses 1 (2 = Ollama unreachable)."""

    def error(self, message: str):
        self.print_usage(sys.stderr)
        self.exit(EXIT_USAGE, f"{self.prog}: error: {message}\n")


def parse_contexts(text: str) -> list[int]:
    try:
        values = sorted({int(x) for x in text.split(",")})
    except ValueError:
        raise UsageError(f"--contexts must be comma-separated integers, got {text!r}") from None
    if not 1 <= len(values) <= 16:
        raise UsageError("--contexts needs 1-16 values")
    bad = [v for v in values if not 256 <= v <= 1_048_576]
    if bad:
        raise UsageError(f"context lengths must be 256-1048576, got {bad}")
    return values


def _ranged(name: str, lo: float, hi: float, cast=int):
    def check(text: str):
        try:
            v = cast(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"{name} must be a number") from None
        if not lo <= v <= hi:
            raise argparse.ArgumentTypeError(f"{name} must be between {lo} and {hi}")
        return v
    return check


def build_parser() -> argparse.ArgumentParser:
    p = Parser(prog="llmlens", description="Local LLM reality profiler.")
    p.add_argument("--version", action="version", version=f"llmlens {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    pr = sub.add_parser("profile", help="measure speed and memory across context lengths")
    pr.add_argument("model", help="Ollama model name, e.g. qwen2.5:3b-instruct-q4_K_M")
    pr.add_argument("--contexts", default=",".join(map(str, DEFAULT_CONTEXTS)))
    pr.add_argument("--host", default=None, help="Ollama URL (default $OLLAMA_HOST or 127.0.0.1:11434)")
    pr.add_argument("--repeats", type=_ranged("--repeats", 1, 10), default=2)
    pr.add_argument("--num-predict", type=_ranged("--num-predict", 16, 2048), default=128)
    pr.add_argument("--interval-ms", type=_ranged("--interval-ms", 50, 5000), default=250)
    pr.add_argument("--timeout", type=_ranged("--timeout", 1, 86400, float), default=600.0)
    g = pr.add_mutually_exclusive_group()
    g.add_argument("--gguf", type=Path, default=None, help="model GGUF file for predictions")
    g.add_argument("--no-gguf", action="store_true", help="skip gguf-inspect predictions")
    pr.add_argument("--db", type=Path, default=None)
    pr.add_argument("--json", action="store_true", help="print the summary as JSON")

    ins = sub.add_parser("inspect", help="run gguf-inspect on a GGUF file")
    ins.add_argument("path", type=Path)
    ins.add_argument("--ctx", default=None)

    doc = sub.add_parser("doctor", help="check that everything llmlens needs is available")
    doc.add_argument("--host", default=None)
    doc.add_argument("--db", type=Path, default=None)
    return p


# ---------------------------------------------------------------- output


def _fmt(v, spec: str = "", none: str = "-") -> str:
    return none if v is None else format(v, spec)


def render_table(summary: RunSummary) -> str:
    gpu = summary.hardware.get("gpu") or {}
    vram_total = gpu.get("vram_total_mib")
    head = (f"model {summary.model}   GPU {gpu.get('name', 'none')}"
            f" ({_fmt(vram_total)} MiB)   Ollama {summary.backend_version or '?'}")
    cols = ("ctx", "prompt", "TTFT ms", "prefill t/s", "decode t/s", "vs base",
            "VRAM peak/total", "in VRAM", "predicted", "flags")
    widths = (6, 7, 8, 11, 10, 7, 15, 7, 9, 0)
    lines = [head, " ".join(c.rjust(w) if w else c for c, w in zip(cols, widths, strict=True))]
    for st in summary.steps:
        j = st.to_json()
        if st.status != "ok":
            lines.append(f"{st.context:>6} {st.status.upper()}: {st.error}")
            continue
        size, size_vram = j["size_bytes"], j["size_vram_bytes"]
        in_vram = f"{size_vram / size:.0%}" if size and size_vram is not None else "-"
        vram = (f"{_fmt(j['peak_vram_mib'])}/{_fmt(vram_total)}"
                if j["peak_vram_mib"] is not None else "-")
        cells = (str(st.context), _fmt(j["prompt_tokens"], ".0f"), _fmt(j["ttft_ms"], ".0f"),
                 _fmt(j["prompt_tps"], ".1f"), _fmt(j["decode_tps"], ".1f"),
                 _fmt(st.speed_ratio, ".0%"), vram, in_vram, _fmt(j["predicted_mib"], ",.0f"),
                 ", ".join(st.flags) or "-")
        lines.append(" ".join(c.rjust(w) if w else c for c, w in zip(cells, widths, strict=True)))
    lines += ["", summary.explanation, f"run {summary.run_id} saved to {summary.db_path}"]
    if summary.warnings:
        lines += ["", "warnings:"] + [f"  - {w}" for w in summary.warnings]
    return "\n".join(lines)


# ---------------------------------------------------------------- commands


def cmd_profile(args) -> int:
    contexts = parse_contexts(args.contexts)
    host = args.host or default_host()
    db_path = args.db or storage.default_db_path()
    try:
        conn = storage.open_db(db_path)
    except storage.SchemaTooNew as e:
        print(f"error: {e}", file=sys.stderr)
        return EXIT_USAGE
    client = OllamaClient(host, timeout_s=args.timeout)
    settings = ProfileSettings(contexts=contexts, repeats=args.repeats,
                               num_predict=args.num_predict, interval_ms=args.interval_ms,
                               timeout_s=args.timeout, gguf_path=args.gguf,
                               use_gguf=not args.no_gguf)
    try:
        summary = Profiler(client, conn, db_path=str(db_path)).run(args.model, settings)
    except BackendUnreachable as e:
        print(f"error: {e}\nIs Ollama running? Try `llmlens doctor`.", file=sys.stderr)
        return EXIT_UNREACHABLE
    except ModelNotFound:
        print(f"error: model {args.model!r} not found. Download it with: ollama pull {args.model}",
              file=sys.stderr)
        return EXIT_NO_MODEL
    except BackendError as e:
        print(f"error: {e}", file=sys.stderr)
        return EXIT_UNREACHABLE
    except KeyboardInterrupt:
        print("\ninterrupted; partial results were saved", file=sys.stderr)
        return EXIT_INTERRUPTED
    finally:
        conn.close()
    if args.json:
        print(json.dumps(summary.to_json(), indent=2))
    else:
        print(render_table(summary))
    return EXIT_OK if summary.status == "completed" else EXIT_STEP_FAILED


def cmd_inspect(args) -> int:
    binary = gguf.find_binary()
    if binary is None:
        print("error: gguf-inspect not found (run `make` in c_core/ or set LLMLENS_GGUF_INSPECT)",
              file=sys.stderr)
        return EXIT_USAGE
    cmd = [str(binary)] + (["--ctx", args.ctx] if args.ctx else []) + [str(args.path)]
    # Pass output through unchanged: same JSON and exit code as gguf-inspect.
    return subprocess.run(cmd).returncode


def cmd_doctor(args) -> int:
    worst = 0
    levels = {"OK": 0, "WARN": 1, "FAIL": 2}

    def report(level: str, what: str, hint: str = "") -> None:
        nonlocal worst
        worst = max(worst, levels[level])
        print(f"[{level:4}] {what}" + (f"\n       -> {hint}" if hint else ""))

    hw = fingerprint()
    report("OK", f"OS: {hw['os']} {hw['kernel']}" + (" (WSL)" if hw["wsl"] else ""))
    host = args.host or default_host()
    try:
        v = OllamaClient(host, timeout_s=5).version()
        report("OK", f"Ollama {v} at {host}")
    except BackendError as e:
        report("FAIL", f"Ollama not reachable at {host}: {e}",
               "start it with `ollama serve`, or install it: curl -fsSL https://ollama.com/install.sh | sh")
    if hw["wsl"] and shutil.which("ollama") is None:
        report("WARN", "Ollama is not installed inside WSL",
               "llmlens measures RAM/swap inside WSL; install Ollama in WSL for correct numbers")
    gpu = hw.get("gpu")
    if gpu:
        report("OK", f"GPU {gpu['name']}, {gpu['vram_total_mib']} MiB, driver {gpu['driver_version']}")
    else:
        report("WARN", "nvidia-smi not available: no GPU telemetry",
               "update the NVIDIA driver on Windows; WSL gets nvidia-smi from it")
    b = gguf.find_binary()
    if b:
        report("OK", f"gguf-inspect: {b}")
    else:
        report("WARN", "gguf-inspect not found", "run `make` in c_core/")
    db = args.db or storage.default_db_path()
    try:
        storage.open_db(db).close()
        report("OK", f"database: {db}")
    except Exception as e:  # noqa: BLE001 - report any failure
        report("FAIL", f"database {db}: {e}", "use --db to pick another location")
    return EXIT_UNREACHABLE if worst == 2 else EXIT_OK


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "profile":
            return cmd_profile(args)
        if args.command == "inspect":
            return cmd_inspect(args)
        return cmd_doctor(args)
    except UsageError as e:
        print(f"llmlens: error: {e}", file=sys.stderr)
        return EXIT_USAGE


if __name__ == "__main__":
    sys.exit(main())
