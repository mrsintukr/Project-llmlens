"""Ollama HTTP client (standard library only).

Ollama streams /api/generate as NDJSON: one JSON object per line. Chunks with
"done": false carry a piece of generated text in "response"; the final chunk
has "done": true plus timing statistics (all durations in nanoseconds).

The network layer is a small `Transport` interface so tests can replace it
with a scripted fake, and the clock is injectable so tests control time.
"""

from __future__ import annotations

import http.client
import json
import os
import socket
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any, Protocol
from urllib.parse import urlsplit

DEFAULT_HOST = "http://127.0.0.1:11434"


class BackendError(Exception):
    """Any failure talking to Ollama: HTTP error, timeout, broken stream."""


class BackendUnreachable(BackendError):
    """Nothing is listening at the configured host."""


class ModelNotFound(BackendError):
    """Ollama answered 404 for the model."""


def normalize_host(host: str | None) -> str:
    """Turn OLLAMA_HOST-style values into a base URL.

    OLLAMA_HOST may be "0.0.0.0", "127.0.0.1:11434" or a full URL. "0.0.0.0"
    means "listen everywhere" on the server; a client must connect to
    localhost instead.
    """
    host = (host or "").strip() or DEFAULT_HOST
    if "://" not in host:
        host = "http://" + host
    parts = urlsplit(host)
    hostname = parts.hostname or "127.0.0.1"
    if hostname == "0.0.0.0":
        hostname = "127.0.0.1"
    port = parts.port or (443 if parts.scheme == "https" else 11434)
    return f"{parts.scheme}://{hostname}:{port}"


def default_host(env: dict[str, str] | os._Environ[str] = os.environ) -> str:
    return normalize_host(env.get("OLLAMA_HOST"))


# ---------------------------------------------------------------- transport


class Transport(Protocol):
    def request_json(self, method: str, path: str, body: dict | None,
                     timeout: float) -> tuple[int, Any]: ...

    def stream_lines(self, path: str, body: dict, timeout: float) -> Iterator[bytes]: ...


class HttpTransport:
    """Real transport over http.client (keeps llmlens free of dependencies)."""

    def __init__(self, base_url: str):
        parts = urlsplit(base_url)
        self._https = parts.scheme == "https"
        self._host = parts.hostname or "127.0.0.1"
        self._port = parts.port or (443 if self._https else 80)

    def _conn(self, timeout: float) -> http.client.HTTPConnection:
        cls = http.client.HTTPSConnection if self._https else http.client.HTTPConnection
        return cls(self._host, self._port, timeout=timeout)

    def _send(self, conn, method: str, path: str, body: dict | None):
        data = None if body is None else json.dumps(body).encode()
        headers = {"Content-Type": "application/json"} if data is not None else {}
        try:
            conn.request(method, path, body=data, headers=headers)
            return conn.getresponse()
        except (ConnectionRefusedError, socket.gaierror) as e:
            raise BackendUnreachable(f"cannot connect to Ollama at {self._host}:{self._port}: {e}") from e
        except (socket.timeout, TimeoutError) as e:
            raise BackendError(f"request to {path} timed out") from e
        except OSError as e:
            raise BackendUnreachable(f"cannot connect to Ollama: {e}") from e

    def request_json(self, method, path, body, timeout):
        conn = self._conn(timeout)
        try:
            resp = self._send(conn, method, path, body)
            raw = resp.read()
            try:
                payload = json.loads(raw) if raw else None
            except ValueError:
                payload = {"error": raw[:200].decode("utf-8", "replace")}
            return resp.status, payload
        except (socket.timeout, TimeoutError) as e:
            raise BackendError(f"request to {path} timed out") from e
        finally:
            conn.close()

    def stream_lines(self, path, body, timeout):
        conn = self._conn(timeout)
        try:
            resp = self._send(conn, "POST", path, body)
            if resp.status != 200:
                raw = resp.read()
                msg = _error_text(raw)
                if resp.status == 404:
                    raise ModelNotFound(msg or "model not found")
                raise BackendError(f"HTTP {resp.status} from {path}: {msg}")
            while True:
                try:
                    line = resp.readline()
                except (socket.timeout, TimeoutError) as e:
                    raise BackendError(f"no data from {path} for {timeout:.0f} s") from e
                if not line:
                    return
                yield line
        finally:
            conn.close()


def _error_text(raw: bytes) -> str:
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict) and "error" in obj:
            return str(obj["error"])
    except ValueError:
        pass
    return raw[:200].decode("utf-8", "replace")


# ---------------------------------------------------------------- results


@dataclass(frozen=True)
class GenerateResult:
    ttft_ms: float | None            # None if no token arrived
    first_token_t: float | None      # clock() seconds
    last_token_t: float | None
    n_chunks: int                    # chunks with non-empty text
    response_text: str
    prompt_eval_count: int | None
    prompt_eval_cached_count: int
    prompt_eval_duration_ns: int | None
    eval_count: int | None
    eval_duration_ns: int | None
    load_duration_ns: int | None
    total_duration_ns: int | None
    done_reason: str | None


@dataclass(frozen=True)
class LoadedModel:
    name: str
    size: int | None          # bytes Ollama allocated for the model in total
    size_vram: int | None     # bytes of that total that sit in GPU memory
    context_length: int | None


def _int(v: Any) -> int | None:
    return v if isinstance(v, int) and not isinstance(v, bool) else None


# ---------------------------------------------------------------- client


class OllamaClient:
    def __init__(self, host: str = DEFAULT_HOST, timeout_s: float = 600.0,
                 transport: Transport | None = None,
                 clock: Callable[[], float] = time.monotonic):
        self.host = normalize_host(host)
        self.timeout_s = timeout_s
        self.transport = transport or HttpTransport(self.host)
        self.clock = clock

    def _json(self, method: str, path: str, body: dict | None = None,
              timeout: float = 15.0) -> Any:
        status, payload = self.transport.request_json(method, path, body, timeout)
        if status == 404:
            raise ModelNotFound(_payload_error(payload) or f"{path}: not found")
        if status != 200:
            raise BackendError(f"HTTP {status} from {path}: {_payload_error(payload)}")
        return payload

    def version(self) -> str | None:
        payload = self._json("GET", "/api/version")
        return payload.get("version") if isinstance(payload, dict) else None

    def show(self, model: str) -> dict:
        payload = self._json("POST", "/api/show", {"model": model})
        if not isinstance(payload, dict):
            raise BackendError("unexpected /api/show response")
        return payload

    def ps(self) -> list[LoadedModel]:
        payload = self._json("GET", "/api/ps")
        out = []
        for m in (payload or {}).get("models") or []:
            if isinstance(m, dict):
                out.append(LoadedModel(
                    name=str(m.get("name") or m.get("model") or ""),
                    size=_int(m.get("size")),
                    size_vram=_int(m.get("size_vram")),
                    context_length=_int(m.get("context_length")) or None,
                ))
        return out

    def find_loaded(self, model: str) -> LoadedModel | None:
        """The /api/ps entry for `model`. Ollama adds ':latest' to bare names."""
        wanted = {model, model if ":" in model else model + ":latest"}
        for m in self.ps():
            if m.name in wanted:
                return m
        return None

    def unload(self, model: str) -> None:
        """Ask Ollama to drop the model from memory (keep_alive 0).

        Used before the baseline sample so 'memory before loading' really is
        that, even if the model was left loaded by an earlier chat.
        """
        self._json("POST", "/api/generate", {"model": model, "keep_alive": 0, "stream": False},
                   timeout=60.0)

    def generate(self, model: str, prompt: str, options: dict,
                 on_first_token: Callable[[], None] | None = None) -> GenerateResult:
        body = {"model": model, "prompt": prompt, "stream": True, "options": options}
        t0 = self.clock()
        first = last = None
        n_chunks = 0
        pieces: list[str] = []
        final: dict | None = None

        for raw in self.transport.stream_lines("/api/generate", body, self.timeout_s):
            line = raw.strip()
            if not line:
                continue
            try:
                chunk = json.loads(line)
            except ValueError as e:
                raise BackendError(f"malformed stream line: {line[:80]!r}") from e
            if not isinstance(chunk, dict):
                raise BackendError(f"unexpected stream line: {line[:80]!r}")
            if "error" in chunk:
                raise BackendError(f"Ollama error: {chunk['error']}")
            text = chunk.get("response")
            if isinstance(text, str) and text:
                now = self.clock()
                if first is None:
                    first = now
                    if on_first_token is not None:
                        on_first_token()
                last = now
                n_chunks += 1
                pieces.append(text)
            if chunk.get("done") is True:
                final = chunk
                break
            if self.clock() - t0 > self.timeout_s:
                raise BackendError(f"generation exceeded {self.timeout_s:.0f} s")

        if final is None:
            raise BackendError("stream ended before the final 'done' message")

        return GenerateResult(
            ttft_ms=None if first is None else (first - t0) * 1000.0,
            first_token_t=first,
            last_token_t=last,
            n_chunks=n_chunks,
            response_text="".join(pieces),
            prompt_eval_count=_int(final.get("prompt_eval_count")),
            prompt_eval_cached_count=_int(final.get("prompt_eval_cached_count")) or 0,
            prompt_eval_duration_ns=_int(final.get("prompt_eval_duration")),
            eval_count=_int(final.get("eval_count")),
            eval_duration_ns=_int(final.get("eval_duration")),
            load_duration_ns=_int(final.get("load_duration")),
            total_duration_ns=_int(final.get("total_duration")),
            done_reason=final.get("done_reason") if isinstance(final.get("done_reason"), str) else None,
        )


def _payload_error(payload: Any) -> str:
    if isinstance(payload, dict) and "error" in payload:
        return str(payload["error"])
    return ""
