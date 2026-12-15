"""Shared fakes: a scripted Ollama, a manual clock, fake GPU and memory."""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import pytest

from llmlens.backend import BackendUnreachable, ModelNotFound
from llmlens.telemetry import GpuReading, MemReading


class FakeClock:
    def __init__(self, t: float = 1000.0):
        self.t = t

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += seconds


def ndjson(*objs) -> list[bytes]:
    return [json.dumps(o).encode() + b"\n" for o in objs]


@dataclass
class ScriptedGenerate:
    """One /api/generate reply. Each text chunk advances the clock."""
    chunks: list[str] = field(default_factory=lambda: ["Hel", "lo"])
    ttft_s: float = 0.2
    per_token_s: float = 0.05
    final: dict = field(default_factory=dict)
    raw_lines: list[bytes] | None = None      # overrides everything when set
    error: Exception | None = None


class FakeTransport:
    """Implements backend.Transport without a network."""

    def __init__(self, clock: FakeClock | None = None):
        self.clock = clock or FakeClock()
        self.json_routes: dict[tuple[str, str], tuple[int, object]] = {}
        self.generate_handler = None           # callable(body) -> ScriptedGenerate
        self.requests: list[tuple[str, str, dict | None]] = []
        self.unreachable = False

    def request_json(self, method, path, body, timeout):
        self.requests.append((method, path, body))
        if self.unreachable:
            raise BackendUnreachable("connection refused")
        if (method, path) not in self.json_routes:
            return 404, {"error": "not found"}
        status, payload = self.json_routes[(method, path)]
        return status, payload(body) if callable(payload) else payload

    def stream_lines(self, path, body, timeout):
        self.requests.append(("POST", path, body))
        if self.unreachable:
            raise BackendUnreachable("connection refused")
        g = self.generate_handler(body)
        if g.error:
            raise g.error
        if g.raw_lines is not None:
            yield from g.raw_lines
            return
        self.clock.advance(g.ttft_s)
        for i, text in enumerate(g.chunks):
            if i:
                self.clock.advance(g.per_token_s)
            yield from ndjson({"response": text, "done": False})
        final = {"response": "", "done": True, "done_reason": "length"}
        final.update(g.final)
        yield from ndjson(final)


class FakeGpu:
    available = True

    def __init__(self, readings: list[GpuReading] | None = None, total: int = 4096):
        self.reading = GpuReading(500, total, 0, 45)
        self.started = self.stopped = False

    def start(self) -> bool:
        self.started = True
        return True

    def stop(self) -> None:
        self.stopped = True

    def latest(self) -> GpuReading:
        return self.reading


class FakeMem:
    def __init__(self, ram: int = 6000, swap: int = 100):
        self.reading = MemReading(ram, swap)

    def __call__(self) -> MemReading:
        return self.reading


@pytest.fixture
def clock():
    return FakeClock()


__all__ = ["FakeClock", "FakeTransport", "ScriptedGenerate", "FakeGpu", "FakeMem",
           "ndjson", "ModelNotFound"]
