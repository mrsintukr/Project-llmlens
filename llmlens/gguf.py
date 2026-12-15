"""Run the Milestone 1 `gguf-inspect` binary and read its JSON report."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from collections.abc import Callable, Mapping
from pathlib import Path

SUPPORTED_SCHEMA = 1
REPO_ROOT = Path(__file__).resolve().parent.parent


class GgufInspectError(Exception):
    def __init__(self, message: str, code: str | None = None):
        super().__init__(message)
        self.code = code


def find_binary(env: Mapping[str, str] = os.environ, repo_root: Path = REPO_ROOT,
                which: Callable[[str], str | None] = shutil.which) -> Path | None:
    """$LLMLENS_GGUF_INSPECT, then c_core/build/gguf-inspect, then PATH."""
    explicit = env.get("LLMLENS_GGUF_INSPECT")
    if explicit:
        p = Path(explicit)
        return p if p.is_file() else None
    built = repo_root / "c_core" / "build" / "gguf-inspect"
    if built.is_file():
        return built
    found = which("gguf-inspect")
    return Path(found) if found else None


def path_from_modelfile(modelfile: str) -> Path | None:
    """The blob path in the 'FROM ...' line of `ollama show --modelfile`.

    Only absolute paths are returned. 'FROM qwen2.5:3b' (a model name) is not
    a file.
    """
    for line in modelfile.splitlines():
        stripped = line.strip()
        if stripped.upper().startswith("FROM "):
            target = stripped[5:].strip().strip('"')
            if target.startswith("/") or (len(target) > 2 and target[1] == ":"):
                return Path(target)
    return None


def inspect(binary: Path, gguf: Path, contexts: list[int],
            run_cmd: Callable[..., subprocess.CompletedProcess] = subprocess.run) -> dict:
    args = [str(binary)]
    if contexts:
        args += ["--ctx", ",".join(str(c) for c in contexts)]
    args.append(str(gguf))
    try:
        cp = run_cmd(args, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError) as e:
        raise GgufInspectError(f"cannot run gguf-inspect: {e}") from e
    if cp.returncode != 0:
        code = message = None
        try:
            err = json.loads(cp.stderr).get("error", {})
            code, message = err.get("code"), err.get("message")
        except (ValueError, AttributeError):
            pass
        raise GgufInspectError(
            f"gguf-inspect exit {cp.returncode}: {message or cp.stderr.strip()[:200]}", code)
    try:
        report = json.loads(cp.stdout)
    except ValueError as e:
        raise GgufInspectError("gguf-inspect printed invalid JSON") from e
    if not isinstance(report, dict) or report.get("schema_version") != SUPPORTED_SCHEMA:
        raise GgufInspectError(
            f"unsupported gguf-inspect schema_version {report.get('schema_version') if isinstance(report, dict) else None}")
    return report


def predicted_mib(report: dict) -> dict[int, float]:
    """context length -> predicted weights + FP16 KV cache (MiB)."""
    kv = report.get("kv_cache") or {}
    out = {}
    for c in kv.get("contexts") or []:
        ctx, mib = c.get("context_length"), c.get("weights_plus_kv_mib")
        if isinstance(ctx, int) and isinstance(mib, (int, float)):
            out[ctx] = float(mib)
    return out
